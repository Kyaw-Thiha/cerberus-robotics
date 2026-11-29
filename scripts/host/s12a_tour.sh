#!/usr/bin/env bash
# Session 12 TRACK A: scene prep, A0 (session-8 tour reproduction with slew + hull repair), then A1 tests.
#
# usage: s12a_tour.sh prep|preview|clip|ppo|adapted|streams|ab
#   prep     materials (light scale 0.36), doors open, occupancy (0.25 m), proxies, footprint. NO cuboid walls:
#            A0 is the session-8 configuration, i.e. scene collision only.
#   preview  physics only, no video: does it walk the route and what does the hull audit say (~2 min)
#   clip     the deliverable run: live chase render + LiDAR/IMU/GT streams in the same process
#   ppo / adapted   the same route and seed with Track B's checkpoints (when they exist)
#
# Everything is parameterised by env vars so a re-run changes one number, not the file.
set -uo pipefail
P="${ISAAC_PY:-/workspace/isaaclab/isaaclab.sh -p}"
DATA="${DATA:-/workspace/cerberus-data}"
REPO="${REPO:-/workspace/cerberus}"
SCENE="${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
SCENE_DIR="${SCENE_DIR:-$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
START="${START:--7.35,1.83}"
OUT="${OUT:-$DATA/s12a}"
ROUTE="${ROUTE:-$OUT/route.json}"
JEPLO="${JEPLO:-third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported}"
JEPLO_ADAPTED="${JEPLO_ADAPTED:-$DATA/s12b/jeplo/adapted_onnx}"
PPO_CKPT="${PPO_CKPT:-policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt}"
MAX_VX="${MAX_VX:-0.5}"
PLANNING_RADIUS="${PLANNING_RADIUS:-0.25}"
SLEW_ACCEL="${SLEW_ACCEL:-1.0}"
HULL_MARGIN="${HULL_MARGIN:-0.06}"
CAP_MIN_VX="${CAP_MIN_VX:-0.20}"
CAP_DISTANCE="${CAP_DISTANCE:-1.00}"
SLOW_RADIUS="${SLOW_RADIUS:-1.0}"
MIN_SPEED_FACTOR="${MIN_SPEED_FACTOR:-0.35}"
export CERBERUS_ON_POD=1 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 CERBERUS_SKIP_MDL_PATH=1
# A0 = scene collision (no cuboid layer); A1's "walls on" variant overrides this to scene_cuboids.usd
export CERBERUS_SCENE_USD_OVERRIDE="${CERBERUS_SCENE_USD_OVERRIDE:-$SCENE_DIR/scene_doors_open.usd}"
cd "$REPO" || exit 1
MODE="${1:-preview}"
mkdir -p "$OUT"

PLAN=(--footprint "$OUT/footprint.json" --planning-radius "$PLANNING_RADIUS" --cost-weight 2.0)

run_tour() {  # run_tour <policy> <out-dir> <models> <extra args...>
    local policy="$1" dir="$2" models="$3"; shift 3
    mkdir -p "$dir"
    # rebuilt per call so A/B runs can change the slew without editing the file
    SPEED=(--max-vx "$MAX_VX" --stop-s 1.0 --slew-accel "${SLEW_ACCEL:-1.0}" --hull-margin "$HULL_MARGIN"
           --cap-min-vx "$CAP_MIN_VX" --cap-distance "$CAP_DISTANCE" --slow-radius "$SLOW_RADIUS"
           --min-speed-factor "$MIN_SPEED_FACTOR" --cross-track-gain "${CROSS_TRACK_GAIN:-1.2}")
    CERBERUS_MAX_LAUNCHES="${CERBERUS_MAX_LAUNCHES:-8}" bash scripts/host/kit_retry.sh -- \
        $P scripts/house_tour.py --scene "$SCENE" --start="$START" --route "$ROUTE" \
        --embodiment go2_arx5 --policy "$policy" --models "$models" --checkpoint "$PPO_CKPT" \
        "${PLAN[@]}" "${SPEED[@]}" --out "$dir" "$@"
}

audit() {  # audit <out-dir>
    local dir="$1"
    $P scripts/host/penetration_audit.py --tour "$dir/tour.npz" --footprint "$OUT/footprint.json" \
        --out "$dir/penetration_audit.json"
    $P scripts/host/arm_stowed_check.py --tour "$dir/tour.npz" --out "$dir/arm.json"
    $P scripts/host/standing_audit.py --tour "$dir/tour.npz" --out "$dir/standing.json"
    $P scripts/host/thrash_analysis.py --tour "$dir/tour.npz" --audit "$dir/penetration_audit.json" \
        --out "$dir/thrash.json"
    python3 - "$dir" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
for name in ("penetration_audit.json", "arm.json", "standing.json"):
    f = d / name
    if not f.exists():
        print(f"[audit] {name}: MISSING"); continue
    data = json.loads(f.read_text())
    keep = {k: data[k] for k in ("penetrating_steps", "steps", "max_depth_m", "worst_rad", "worst_joint",
                                 "standing_share", "moving_share") if k in data}
    print(f"[audit] {name}: {json.dumps(keep)}")
    if name == "penetration_audit.json":
        segs = sorted(data.get("segments", []), key=lambda r: -float(r.get("max_depth_m", 0)))[:3]
        for seg in segs:
            print(f"[audit] worst segment t={seg.get('t_start_s')}-{seg.get('t_end_s')} "
                  f"depth={seg.get('max_depth_m')} at ({seg.get('worst_x')},{seg.get('worst_y')}) "
                  f"goal={seg.get('goal_index')} note={seg.get('note')}")
PY
}

gate() {  # gate <out-dir> <clip>
    local dir="$1" clip="$2"
    command -v ffprobe >/dev/null 2>&1 || apt-get install -y -qq ffmpeg >/dev/null 2>&1 || true
    $P scripts/host/clip_qa.py "$clip" --camera chase --poses "${clip%.mp4}.poses.json" \
        --log "$dir/tour.npz" --assembly "${clip%.mp4}.assembly.json" --run-json "$dir/tour.json" \
        --long --json "${clip%.mp4}.qa.json"
}

case "$MODE" in
prep)
    set -e
    step() { echo "[prep $(date -u +%H:%M:%S)] $*"; }
    step "materials preview (light scale ${LIGHT_SCALE:-0.36})"
    $P scripts/scene_materials_to_preview.py --usd "$SCENE_DIR/start_result_interaction.usd" \
        --light-scale "${LIGHT_SCALE:-0.36}" --json "$OUT/materials.json"
    step "doors open"
    $P scripts/host/open_doors.py --usd "$SCENE_DIR/scene_preview_metric.usd" --apply
    step "occupancy grid (planning radius 0.25 m)"
    $P scripts/build_occupancy.py --scene "$SCENE" --robot-radius 0.25 --floor-z 0.0 --out-dir "$OUT/occupancy"
    step "scan proxy and floor-only proxy"
    $P scripts/build_scan_proxy.py --scene "$SCENE" --floor-z 0.0 --force
    $P scripts/build_floor_proxy.py --scene "$SCENE" --floor-z 0.0 --force
    step "footprint (oriented body + stowed arm)"
    $P scripts/host/footprint_from_usd.py --usd data/assets/go2_arx5/go2_arx5.usd --out "$OUT/footprint.json"
    step "done: tour override $SCENE_DIR/scene_doors_open.usd"
    ;;
preview)
    run_tour jeplo "$OUT/prev_a0" "$JEPLO" --max-total-time 70 --min-net 3 --no-streams
    audit "$OUT/prev_a0"
    ;;
clip)
    run_tour jeplo "$OUT/tour_a0" "$JEPLO" --max-total-time 130 --min-net 6 \
        --video "$OUT/02_house_tour_jeplo.mp4" --video-fps 25 --video-resolution "${VIDEO_RES:-1280x720}"
    audit "$OUT/tour_a0"
    gate "$OUT/tour_a0" "$OUT/02_house_tour_jeplo.mp4"
    ;;
ppo)
    # Track B's payload-trained legs-only policy (R2 s12/b/ppo/) deployed by joint NAME on the fused body
    PPO_CKPT="${PPO_CKPT_S12B:-$DATA/s12b/ppo/go2_ppo_payload_v1_candidate.pt}"
    run_tour ppo "$OUT/tour_ppo" "$JEPLO" --max-total-time 130 --min-net 6 \
        --video "$OUT/01_ppo_house_tour.mp4" --video-fps 25 --video-resolution "${VIDEO_RES:-1280x720}"
    audit "$OUT/tour_ppo"
    gate "$OUT/tour_ppo" "$OUT/01_ppo_house_tour.mp4"
    ;;
adapted)
    run_tour jeplo "$OUT/tour_adapted" "$JEPLO_ADAPTED" --max-total-time 130 --min-net 6 \
        --video "$OUT/08_jeplo_adapted_tour.mp4" --video-fps 25 --video-resolution "${VIDEO_RES:-1280x720}"
    audit "$OUT/tour_adapted"
    gate "$OUT/tour_adapted" "$OUT/08_jeplo_adapted_tour.mp4"
    ;;
streams)
    run_tour jeplo "$OUT/tour_streams" "$JEPLO" --max-total-time 130 --min-net 6
    audit "$OUT/tour_streams"
    ;;
ab)
    # A4: the same route and seed with the command slew on and off, physics only (camera-less)
    SLEW_ACCEL=0 run_tour jeplo "$OUT/ab_off" "$JEPLO" --max-total-time 130 --min-net 6 --no-streams
    audit "$OUT/ab_off"
    Slew_on=1 SLEW_ACCEL=1.0 run_tour jeplo "$OUT/ab_on" "$JEPLO" --max-total-time 130 --min-net 6 --no-streams
    audit "$OUT/ab_on"
    ;;
*)
    echo "usage: s12a_tour.sh prep|preview|clip|ppo|adapted|streams|ab" >&2
    exit 2
    ;;
esac
