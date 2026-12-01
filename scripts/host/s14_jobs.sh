#!/usr/bin/env bash
# Session 13 jobs, run INSIDE the Isaac container on the scene VM (the host queue calls this through vm_container.sh).
#
#   scripts/host/s14_jobs.sh prep                 materials, doors, occupancy, proxies, footprint (no video)
#   scripts/host/s14_jobs.sh probe                the render gate: one Kit launch + a 4 s house clip whose first
#                                                 still must pass the clip-QA still checks (non-empty, non-black)
#   scripts/host/s14_jobs.sh tour adapted|released|extended|ppo
#                                                 one physics tour with the 02-style chase render and the SLAM streams
#   scripts/host/s14_jobs.sh compose             02 (chase|map), 03 (chase|LiDAR) and 09 (released vs adapted)
#   scripts/host/s14_jobs.sh gate NAME...         clip_qa on the named clips in $OUT
#   scripts/host/s14_jobs.sh floor_ab             open-floor straight test, adapted vs released, low vs high speed
#   scripts/host/s14_jobs.sh limiter              limiter A/B, N=10 seeds, with and without the limiter
#
# Paths are the image's: repo /workspace/cerberus, data /workspace/cerberus-data. Override with env vars.
set -uo pipefail
P="${ISAAC_PY:-/workspace/isaaclab/isaaclab.sh -p}"
DATA="${DATA:-/workspace/cerberus-data}"
REPO="${REPO:-/workspace/cerberus}"
SCENE="${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
SCENE_DIR="${SCENE_DIR:-$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
OUT="${OUT:-$DATA/s14}"
ROUTE="${ROUTE:-$OUT/route.json}"
START="${START:--3.75,0.73}"
SEED="${SEED:-0}"
JEPLO="${JEPLO:-third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported}"
JEPLO_ADAPTED="${JEPLO_ADAPTED:-$DATA/s12b/jeplo/adapted_onnx}"
PPO_ONNX="${PPO_ONNX:-$DATA/s12b/ppo/go2_ppo_payload_v1_candidate.onnx}"
PPO_SPEC="${PPO_SPEC:-$DATA/s12b/ppo/obs_spec.json}"
PPO_CKPT="${PPO_CKPT:-policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt}"
VIDEO_RES="${VIDEO_RES:-1920x1080}"
VIDEO_TILE="${VIDEO_TILE:-960x1080}"
VIDEO_FPS="${VIDEO_FPS:-25}"
export CERBERUS_ON_POD=1 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 CERBERUS_SKIP_MDL_PATH=1
export CERBERUS_STARTUP_WINDOW_S="${CERBERUS_STARTUP_WINDOW_S:-1500}"
export CERBERUS_MAX_LAUNCHES="${CERBERUS_MAX_LAUNCHES:-8}"
export CERBERUS_SCENE_USD_OVERRIDE="${CERBERUS_SCENE_USD_OVERRIDE:-$SCENE_DIR/scene_doors_open.usd}"
# session 16 item 3: walls AND door jambs carry exact triangle colliders from the real meshes (the `colliders` job
# writes the wrapper). Off by default so the s15 baseline still describes the scene it was measured on.
if [[ "${S16_COLLIDERS:-0}" == "1" ]]; then
    export CERBERUS_SCENE_USD_OVERRIDE="$SCENE_DIR/scene_walls_colliders.usd"
fi
cd "$REPO" || exit 1
mkdir -p "$OUT"
say() { echo "[s14-job $(date -u +%H:%M:%S)] $*"; }
ensure_ffmpeg() {
    command -v ffmpeg >/dev/null 2>&1 && return 0
    say "ffmpeg missing in the image; installing (compose/gate need it)"
    apt-get install -y -qq ffmpeg >/dev/null 2>&1 || say "ffmpeg install failed"
    command -v ffmpeg >/dev/null 2>&1
}

# route file: the 3-stop a0 route for the first clip, the 7-stop s9 route for the extended run
route_for() {
    case "$1" in
        extended) echo "${ROUTE_EXT:-$OUT/route_ext.json}" ;;
        *) echo "$ROUTE" ;;
    esac
}

tour() {  # tour <policy> <models> <name> <route> <max_s> <min_net> <extra...>
    local policy="$1" models="$2" name="$3" route="$4" max_s="$5" min_net="$6"; shift 6
    say "tour $name ($policy) route=$route max=${max_s}s min_net=$min_net m"
    local dir="$OUT/$name"
    mkdir -p "$dir"
    local video=()
    if [[ "${NO_VIDEO:-0}" != "1" ]]; then
        video=(--video "$dir/$name.mp4" --video-fps "$VIDEO_FPS" --video-resolution "$VIDEO_RES" --video-tile "$VIDEO_TILE")
    fi
    # --out keeps tour.npz, tour.json and streams/ beside the clip; without it they land in outputs/scratch/tours
    # Session 14 command rules for JEPLO, read from the authors' tables: the policy was trained on STEP commands
    # whose nonzero planar speeds are 0.5-1.0 m/s, so a nonzero planar command is never below 0.5 m/s, a stop is an
    # exact zero, the clearance cap is a two-level switch (0.5 / 0.9 m/s) and there is no slew through 0-0.5 m/s.
    # Sharp corners are taken by stopping and rotating in place (their trained rotation mode).
    local cmd=() s16=()
    if [[ "${S16_STACK:-0}" == "1" ]]; then
        # session 16 planner stack on the physics robot: the global backend + local follower + capability shaper
        # replace the circle-planner/pure-pursuit/slew chain, so its speed flags do not apply
        cmd=()
        s16=(--planner "${S16_PLANNER:-lattice_hull}" --capabilities "${S16_CAPS:-jeplo_adapted}")
        say "s16 stack: ${s16[*]}"
    elif [[ "$policy" == "jeplo" ]]; then
        cmd=(--max-vx "${MAX_VX_ARG:-0.9}" --stop-s 0.6 --slew-accel 50 --slew-yaw 3.0 \
             --cap-min-vx 0.5 --cap-distance 0.70 --cap-step-bands \
             --stop-mode step --min-command-speed 0.5 --capture-radius "${CAPTURE_RADIUS_ARG:-0.35}" \
             --rotate-in-place-rad 0.7 --slow-radius 0.45 --min-speed-factor 0.6)
    else
        cmd=(--max-vx "${MAX_VX_ARG:-0.8}" --stop-s 0.6 --slew-accel 1.5 --slew-yaw 2.0 \
             --cap-min-vx 0.15 --cap-distance 0.60 --slow-radius 0.8 --min-speed-factor 0.35)
    fi
    bash scripts/host/kit_retry.sh -- $P scripts/house_tour.py --scene "$SCENE" --start="$START" --out "$dir" \
        --route "$route" --seed "$SEED" --embodiment go2_arx5 --policy "$policy" --models "$models" \
        --checkpoint "$PPO_CKPT" --footprint "$OUT/footprint.json" \
        --planning-radius "${PLANNING_RADIUS_ARG:-0.25}" --cost-weight 2.0 \
        --hull-margin "${HULL_MARGIN_ARG:-0.04}" \
        --cross-track-gain "${CROSS_TRACK_GAIN_ARG:-2.0}" \
        --chase-height "${CHASE_HEIGHT_ARG:-1.45}" --chase-pitch "${CHASE_PITCH_ARG:-18.0}" \
        --max-total-time "$max_s" --min-net "$min_net" "${cmd[@]}" "${s16[@]}" "${video[@]}" "$@"
    local rc=$?
    audit "$dir"
    return $rc
}

audit() {  # audit <dir>
    local dir="$1"
    $P scripts/host/penetration_audit.py --tour "$dir/tour.npz" --footprint "$OUT/footprint.json" \
        --out "$dir/penetration_audit.json" || say "penetration audit failed"
    $P scripts/host/arm_stowed_check.py --tour "$dir/tour.npz" --out "$dir/arm.json" || say "arm check failed"
    $P scripts/host/standing_audit.py --tour "$dir/tour.npz" --out "$dir/standing.json" || say "standing audit failed"
    $P scripts/host/thrash_analysis.py --tour "$dir/tour.npz" --audit "$dir/penetration_audit.json" \
        --out "$dir/thrash.json" || say "thrash analysis failed"
    python3 - "$dir" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
for name in ("penetration_audit.json", "arm.json", "standing.json", "thrash.json"):
    f = d / name
    if not f.exists():
        print(f"[audit] {name}: MISSING"); continue
    data = json.loads(f.read_text())
    keep = {k: data[k] for k in ("penetrating_steps", "steps", "max_depth_m", "worst_joint",
                                 "standing_share", "front_rear_ratio", "roll_pitch_rate_p99") if k in data}
    print(f"[audit] {name}: {json.dumps(keep)}")
PY
}

gate() {  # gate <clip.mp4> [run-dir]
    local clip="$1" dir="${2:-$(dirname "$1")}"
    command -v ffprobe >/dev/null 2>&1 || apt-get install -y -qq ffmpeg >/dev/null 2>&1 || true
    $P scripts/host/clip_qa.py "$clip" --camera chase --poses "${clip%.mp4}.poses.json" \
        --log "$dir/tour.npz" --assembly "${clip%.mp4}.assembly.json" --run-json "$dir/tour.json" \
        --long --json "${clip%.mp4}.qa.json"
}

gate_composed() {  # a half-split has no pose log of its own: media checks + the render it was composed from
    local clip="$1"
    command -v ffprobe >/dev/null 2>&1 || apt-get install -y -qq ffmpeg >/dev/null 2>&1 || true
    $P scripts/host/clip_qa.py "$clip" --media-only --min-duration 5 --json "${clip%.mp4}.qa.json"
}

MODE="${1:-probe}"; shift || true
case "$MODE" in
audit)
    audit "${2:-$OUT/tour_adapted}"
    ;;
prep)
    # session 14 item 1d: the house's white walls pushed the delivered frames past the 200 mean ceiling at light
    # scale 0.36, so the materials preview is rendered at 0.30 (the exposure gate measures the render, not the probe)
    LIGHT_SCALE="${LIGHT_SCALE:-0.30}" OUT="$OUT" bash scripts/host/s12a_tour.sh prep
    ;;
penlink)
    # session 16 item 3: per-link penetration against the real wall/jamb triangles, for every tour this run recorded.
    # Pure numpy+pxr, so it runs in this python without Kit. The gate threshold is the audit's flag (config default
    # PENLINK_GATE_M). A tour over the gate FAILS the job: this audit IS the penetration gate now.
    FAILED=0
    for dir in ${PENLINK_TOURS:-$OUT/tour_s16 $OUT/tour_baseline $OUT/tour_s16_r1 $OUT/tour_s16_r2 $OUT/tour_s16_r3 $OUT/tour_dollhouse $OUT/push}; do
        [[ -f "$dir/tour.npz" ]] || { [[ -f "$dir/push.npz" ]] && tour_file="$dir/push.npz" || continue; }
        tour_file="${tour_file:-$dir/tour.npz}"
        $P scripts/host/link_penetration_audit.py --tour "$tour_file" \
            --urdf data/assets/go2_arx5/urdf/go2_arx5.urdf \
            --scene-usd "$SCENE_DIR/scene_walls_colliders.usd" \
            --plan "$dir/plan_s16.json" --gate-threshold-m "${PENLINK_GATE_M:-0.02}" \
            --out "$dir/link_penetration.json" || { say "penetration gate failed for $dir"; FAILED=1; }
        unset tour_file
    done
    [[ "$FAILED" == "0" ]] || exit 1
    ;;
push)
    # item 3b: drive into a wall found in the grid; the record is audited per link by link_penetration_audit
    dir="$OUT/push"; mkdir -p "$dir"
    $P scripts/s16_push_wall.py --scene "$SCENE" --start="$START" --models "$JEPLO_ADAPTED" \\
        --out-dir "$dir" || { say "push-into-wall test failed (ejection or tunnelling)"; exit 1; }
    ;;
colliders)
    # session 16 item 3: author exact triangle colliders on every wall and door-jamb mesh, then verify by re-opening
    # the composed wrapper (exit 1 if any selected mesh lacks the APIs) and inventory what the scene actually has.
    say "authoring wall/jamb colliders on $SCENE_DIR/scene_doors_open.usd"
    $P scripts/host/author_wall_colliders.py --usd "$SCENE_DIR/scene_doors_open.usd" --apply \
        --json "$OUT/wall_colliders.json" || { say "collider authoring failed"; exit 1; }
    $P scripts/host/author_wall_colliders.py --usd "$SCENE_DIR/scene_walls_colliders.usd" --check \
        || { say "collider CHECK failed: a selected wall mesh has no collider"; exit 1; }
    $P scripts/host/collider_audit.py --scene-usd "$SCENE_DIR/scene_walls_colliders.usd" \
        --json "$OUT/collider_audit.json" || { say "collider inventory failed"; exit 1; }
    ;;
smokepath)
    # session 17 item 1: the first job on every VM. Loads the deployment env, loads each policy path and steps it,
    # printing one flushed line per stage with wall clock, RSS and GPU memory, and writing smoke.json. A host that
    # cannot do this cannot do anything else either, and a stage line says which one died.
    dir="$OUT/smoke"; mkdir -p "$dir"
    for spec in "adapted:$JEPLO_ADAPTED" "ppo:$PPO_ONNX" "flat:$JEPLO_ADAPTED"; do
        policy="${spec%%:*}"; models="${spec#*:}"
        args=(--scene "$SCENE" --start="$START,0" --out-dir "$dir/$policy")
        case "$policy" in
            adapted) args+=(--policy adapted --models "$models") ;;
            ppo) args+=(--policy ppo --policy-onnx "$models") ;;
            flat) args+=(--policy adapted --models "$models" --env flat) ;;
        esac
        $P scripts/smoke_policy_path.py "${args[@]}" || { say "smoke_policy_path $policy FAILED"; exit 1; }
    done
    [[ -s "$dir/adapted/smoke.json" && -s "$dir/ppo/smoke.json" && -s "$dir/flat/smoke.json" ]] || {
        say "smoke: an expected smoke.json is missing"; exit 1; }
    ;;
probe)
    say "Kit launch probe (no env)"
    $P scripts/host/kit_min_probe.py --seconds 6 || { say "PROBE FAILED: Kit did not launch"; exit 1; }
    say "4 s house clip for the render gate"
    local_dir="$OUT/probe"; mkdir -p "$local_dir"
    $P scripts/house_tour.py --scene "$SCENE" --start="$START" --route "${ROUTE_SMOKE:-$ROUTE}" --seed "$SEED" \
        --embodiment go2_arx5 --policy jeplo --models "$JEPLO_ADAPTED" \
        --footprint "$OUT/footprint.json" --planning-radius 0.25 \
        --max-total-time 5 --min-net 0 --no-streams --hull-margin 0.04 \
        --video "$local_dir/probe.mp4" --video-fps 5 --video-resolution "$VIDEO_RES" || \
        say "probe tour returned non-zero (a 5 s probe reaches no goal; the render test decides)"
    [[ -s "$local_dir/probe.mp4" ]] || { say "PROBE FAILED: the house clip did not render"; exit 1; }
    # the image has no ffmpeg binary; imageio (which wrote the clip) can read a frame back with its bundled backend
    $P - "$local_dir/probe.mp4" "$local_dir/probe_still.json" <<'PYRENDER'
import json, sys
import numpy as np
import imageio.v2 as iio
reader = iio.get_reader(sys.argv[1], "ffmpeg")
frames = reader.get_data(2)
reader.close()
rgb = np.asarray(frames, dtype=np.float64)[..., :3]
report = {"frame_index": 2, "shape": list(rgb.shape), "mean": round(float(rgb.mean()), 2),
          "std": round(float(rgb.std()), 2), "unique_values": int(len(np.unique(rgb)))}
# 8-bit RGB has at most 256 levels; "not flat" means many of them are used
report["passed"] = bool(report["mean"] > 10.0 and report["std"] > 8.0 and report["unique_values"] > 32)
open(sys.argv[2], "w").write(json.dumps(report, indent=2) + "\n")
print("[probe] render frame " + json.dumps(report))
raise SystemExit(0 if report["passed"] else 1)
PYRENDER
    [[ $? -eq 0 ]] || { say "PROBE FAILED: the rendered frame is empty/black (see probe_still.json)"; exit 1; }
    say "PROBE PASSED"
    ;;
tour)
    which="${1:?tour needs adapted|released|extended|ppo}"
    case "$which" in
        adapted) tour jeplo "$JEPLO_ADAPTED" tour_adapted "$ROUTE" 130 6 ;;
        short) tour jeplo "$JEPLO_ADAPTED" tour_short "${ROUTE_SHORT:-$OUT/route_short.json}" 50 3 ;;
        tune1)
            # camera-less controller iteration: stronger cross-track tracking, slightly slower, no streams
            NO_VIDEO=1 CROSS_TRACK_GAIN_ARG=2.0 MAX_VX_ARG=0.45 \
                tour jeplo "$JEPLO_ADAPTED" tour_tune1 "$ROUTE" 130 6 --no-streams ;;
        tune2)
            NO_VIDEO=1 CROSS_TRACK_GAIN_ARG=2.5 MAX_VX_ARG=0.40 \
                tour jeplo "$JEPLO_ADAPTED" tour_tune2 "$ROUTE" 130 6 --no-streams ;;
        adapted_safe)
            MAX_VX_ARG=0.4 HULL_MARGIN_ARG=0.05 PLANNING_RADIUS_ARG=0.30 \
                tour jeplo "$JEPLO_ADAPTED" tour_adapted_safe "$ROUTE" 170 6 ;;
        # 100 s of sim is 60-90 s of walking plus the stop dwells; rendering runs at ~0.3x real time on the L40,
        # so a 190 s cap would cost an hour of wall clock for the same footage
        extended) tour jeplo "$JEPLO_ADAPTED" tour_extended "$(route_for extended)" 100 8 ;;
        released) tour jeplo "$JEPLO" tour_released "$ROUTE" 90 6 ;;
        # session 14: the preview run before any long tour (camera + letterbox + gate on real footage), then the
        # per-chapter routes planned from the grid (R1 kitchen->dining, R2 another wing, R3 the longest/SLAM, R5 the
        # table). Each route is recorded ONCE; the layouts are rendered from that recording.
        preview) tour jeplo "$JEPLO_ADAPTED" tour_preview "$ROUTE" 70 6 ;;
        smoke)
            # session 15 smoke test: a real render, short enough to answer "does this job type produce files"
            # before a long run is queued (rule 1)
            tour jeplo "$JEPLO_ADAPTED" tour_smoke "${ROUTE_SMOKE:-$ROUTE}" \
                "${TOUR_SMOKE_MAX_S:-12}" 0 --no-streams ;;

        # session 15: the render is ~0.25x real time, so each chapter is capped at 45-60 s of walking (10-15 min of
        # wall clock) instead of burning the 120-160 s cap on a route the policy may not finish
        r1) tour jeplo "$JEPLO_ADAPTED" tour_r1 "${ROUTE_R1:-$OUT/route_r1.json}" "${TOUR_MAX_S:-45}" "${TOUR_MIN_NET:-5}" ;;
        r2) tour jeplo "$JEPLO_ADAPTED" tour_r2 "${ROUTE_R2:-$OUT/route_r2.json}" "${TOUR_MAX_S:-45}" "${TOUR_MIN_NET:-5}" ;;
        r3) tour jeplo "$JEPLO_ADAPTED" tour_r3 "${ROUTE_R3:-$OUT/route_r3.json}" "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-6}" ;;
        r5) tour jeplo "$JEPLO_ADAPTED" tour_r5 "${ROUTE_R5:-$OUT/route_r5.json}" "${TOUR_MAX_S:-45}" "${TOUR_MIN_NET:-4}" ;;
        # session 16 item 1: the s16 stack (lattice_hull + jeplo_adapted) on the s15 house route and its stalls, and
        # the old chain (circle planner + slewed follower) on the same route as the s15-style baseline
        s16) S16_STACK=1 tour jeplo "$JEPLO_ADAPTED" tour_s16 "$ROUTE" "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-5}" ;;
        # item 1: the same route with the time cap lifted, so "did not finish" means the route, not the clock
        s16_long) S16_STACK=1 tour jeplo "$JEPLO_ADAPTED" tour_s16_long "$ROUTE" "${LONG_MAX_S:-150}" \
            "${LONG_MIN_NET:-8}" ;;
        s16_r1) S16_STACK=1 ROUTE="$OUT/route_r1.json" tour jeplo "$JEPLO_ADAPTED" tour_s16_r1 "$OUT/route_r1.json" "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-4}" ;;
        s16_r2) S16_STACK=1 tour jeplo "$JEPLO_ADAPTED" tour_s16_r2 "${ROUTE_R2:-$OUT/route_r2.json}" "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-4}" ;;
        s16_r3) S16_STACK=1 tour jeplo "$JEPLO_ADAPTED" tour_s16_r3 "${ROUTE_R3:-$OUT/route_r3.json}" "${TOUR_MAX_S:-75}" "${TOUR_MIN_NET:-5}" ;;
        baseline) tour jeplo "$JEPLO_ADAPTED" tour_baseline "$ROUTE" "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-5}" ;;
        # item 2: the dollhouse cutaway on the same route as the chase camera (ceiling hidden, high ring)
        dollhouse) S16_STACK=1 tour jeplo "$JEPLO_ADAPTED" tour_dollhouse "${ROUTE_DOLLHOUSE:-$ROUTE}" \
            "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-5}" --camera-preset dollhouse ;;
        # item 3b: drive into a wall found in the grid; the record is audited per link by link_penetration_audit
        # item 8: a route that RETURNS to the start room, so KISS-SLAM has a loop to close
        loop) S16_STACK=1 tour jeplo "$JEPLO_ADAPTED" tour_loop "${ROUTE_LOOP:-$OUT/route_loop.json}" \
            "${LOOP_MAX_S:-120}" "${LOOP_MIN_NET:-3}" ;;
        baseline_r1) tour jeplo "$JEPLO_ADAPTED" tour_baseline_r1 "${ROUTE_R1:-$OUT/route_r1.json}" "${TOUR_MAX_S:-60}" "${TOUR_MIN_NET:-4}" ;;
        # session 15 rule 3: the JEPLO-slow export on one route, same seed as the adapted run it is compared with
        slow)
            slow_models="${JEPLO_SLOW:-$DATA/s14slow}"
            slow_route="${ROUTE_SLOW:-$OUT/route_r4.json}"
            [[ -f "$slow_route" ]] || slow_route="$ROUTE"
            tour jeplo "$slow_models" tour_slow "$slow_route" "${SLOW_MAX_S:-120}" "${SLOW_MIN_NET:-8}" ;;
        # the proven s14 route: 3 stops, walked 4/4 in session 14 -- used when a planned route stalls
        proven) tour jeplo "$JEPLO_ADAPTED" tour_proven "${ROUTE_PROVEN:-$OUT/route.json}" \
            "${TOUR_MAX_S:-30}" "${TOUR_MIN_NET:-4}" ;;
        r4slow)
            slow_models="${JEPLO_SLOW:-$DATA/s14slow}"
            tour jeplo "$slow_models" tour_r4slow "${ROUTE_R4:-$OUT/route_r4.json}" "${SLOW_MAX_S:-120}" \
                "${SLOW_MIN_NET:-8}" ;;
        hero)
            # the title card's hero shot: the robot walking away from a camera behind-left, ARM stowed
            dir="$OUT/hero"; mkdir -p "$dir"
            $P scripts/house_tour.py --scene "$SCENE" --start="$START" --out "$dir" --route "${ROUTE_HERO:-$OUT/route_hero.json}" \
                --seed "$SEED" --embodiment go2_arx5 --policy jeplo --models "$JEPLO_ADAPTED" \
                --footprint "$OUT/footprint.json" --planning-radius 0.25 --max-vx 0.7 --max-total-time 14 --min-net 1.0 \
                --stop-mode step --min-command-speed 0.5 --capture-radius 0.35 --cap-min-vx 0.5 --cap-distance 0.70 \
                --cap-step-bands --slow-radius 0.45 \
                --video "$OUT/00_title_hero.mp4" --video-fps 25 --video-resolution "$VIDEO_RES" --video-tile "$VIDEO_TILE" \
                --video-max-s 9 --no-streams --camera-lateral 0.5 || say "hero render failed"
            ;;
        # PPO: --policy ppo routes to the ONNX actor; with --policy jeplo the JEPLO branch ignores --policy-onnx
        ppo) tour ppo "$JEPLO_ADAPTED" tour_ppo "$ROUTE" 90 6 --policy-onnx "$PPO_ONNX" ;;
        *) say "unknown tour $which"; exit 2 ;;
    esac
    ;;
compose)
    ensure_ffmpeg || { say "compose needs ffmpeg"; exit 1; }
    P2="${PY:-python3}"
    FFMPEG="${FFMPEG:-ffmpeg}"
    compose_one() {  # compose_one <panel> <tour-dir> <out>
        local panel="$1" dir="$2" out="$3"
        local work; work="$(mktemp -d)"
        # PANEL_ARGS carries panel-specific flags (e.g. --footprint 0.604,0.324 --door-zones plan_s16.json)
        # shellcheck disable=SC2086
        "$P2" scripts/render_data_panel.py --log "$dir/tour.npz" --panel "$panel" --width 960 --height 1080 \
            --fps "$VIDEO_FPS" --caption "$4" --rooms "$ROOMS" ${PANEL_ARGS:-} --out "$work/$panel.mp4" || return 1
        "$FFMPEG" -y -loglevel error -i "$dir/$(basename "$dir").mp4" \
            -vf "scale=960:1080:force_original_aspect_ratio=increase,crop=960:1080,fps=$VIDEO_FPS" \
            -c:v libx264 -crf 20 -pix_fmt yuv420p "$work/chase.mp4" || return 1
        # the data panel burns its own header; a second caption over it would collide
        "$P2" scripts/compose_half_split.py --left "$work/chase.mp4" --right "$work/$panel.mp4" \
            --left-text "Chase camera (render)" --right-text "" --out "$out" || return 1
        rm -rf "$work"
    }
    # the clip lives beside the tour log; each tour wrote <dir>/<name>.mp4 with <name> = dirname.
    # COMPOSE_TOUR / COMPOSE_MAP_NAME / COMPOSE_LIDAR_NAME let one recording feed the chapter it belongs to
    # (session 14: each route is recorded once and the layouts are rendered from that recording).
    # session 15: one recording per route, one layout per chapter; COMPOSE_KIND picks which route is being composed
    # the panel needs the route that tour actually drove (room names on the map), not a shared default
    KIND="${COMPOSE_KIND:-r1}"
    ROOMS="${ROUTE_ROOMS:-$OUT/route_${KIND}.json}"
    [[ -f "$ROOMS" ]] || ROOMS="$ROUTE"
    case "$KIND" in
        r1) CT="${COMPOSE_TOUR:-$OUT/tour_r1}"; MAP_NAME="${COMPOSE_MAP_NAME:-02_route_r1_chase_map}"
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-03_route_r1_chase_lidar}" ;;
        r2) CT="${COMPOSE_TOUR:-$OUT/tour_r2}"; MAP_NAME="${COMPOSE_MAP_NAME:-04_route_r2_chase_map}"
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-05_route_r2_chase_lidar}" ;;
        r3) CT="${COMPOSE_TOUR:-$OUT/tour_r3}"; MAP_NAME="${COMPOSE_MAP_NAME:-07_route_r3_chase_map}"
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-}" ;;
        # session 16 chapters: one recording per route, one layout per chapter, never the same route twice
        s16a) CT="${COMPOSE_TOUR:-$OUT/tour_s16}"; MAP_NAME=""
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-01_house_a_policy_lidar}" ;;
        s16b) CT="${COMPOSE_TOUR:-$OUT/tour_s16_r1}"; MAP_NAME=""
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-02_house_b_footprint}"
            LIDAR_PANEL="footprint"; export PANEL_ARGS="--footprint 0.604,0.324 --door-zones $CT/plan_s16.json" ;;
        s16c) CT="${COMPOSE_TOUR:-$OUT/tour_s16_r2}"; MAP_NAME="${COMPOSE_MAP_NAME:-03_house_c_chase_map}"
            LIDAR_NAME="" ;;
        s16g) CT="${COMPOSE_TOUR:-$OUT/tour_s16_r3}"; MAP_NAME="${COMPOSE_MAP_NAME:-07_gait_telemetry}"
            PANEL_KIND="gait"; LIDAR_NAME="" ;;
        r5) CT="${COMPOSE_TOUR:-$OUT/tour_r5}"; MAP_NAME="${COMPOSE_MAP_NAME:-08_route_r5_chase_map}"
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-}" ;;
        proven) CT="${COMPOSE_TOUR:-$OUT/tour_proven}"
            MAP_NAME="${COMPOSE_MAP_NAME:-04_route_kitchen_dining_chase_map}"
            LIDAR_NAME="${COMPOSE_LIDAR_NAME:-05_route_kitchen_dining_chase_lidar}"
            ROOMS="${ROUTE_ROOMS:-$OUT/route.json}" ;;
        *) CT="${COMPOSE_TOUR:-$OUT/tour_adapted}"; MAP_NAME="${COMPOSE_MAP_NAME:-02_adapted_chase_map}"
           LIDAR_NAME="${COMPOSE_LIDAR_NAME:-03_adapted_chase_lidar}" ;;
    esac
    PANEL_KIND="${PANEL_KIND:-map}"
    [[ -n "$MAP_NAME" ]] && compose_one "$PANEL_KIND" "$CT" "$OUT/$MAP_NAME.mp4" \
        "JEPLO fine-tuned in our simulation with the arm mass randomised | map: ground truth" \
        "Map (ground truth, planner occupancy)"
    if [[ -n "$LIDAR_NAME" ]]; then
        compose_one "${LIDAR_PANEL:-lidar}" "$CT" "$OUT/$LIDAR_NAME.mp4" \
            "JEPLO fine-tuned in our simulation with the arm mass randomised | LiDAR: simulated 32-beam" \
            "LiDAR (simulated, sensor frame, ground-truth pose)"
    fi
    if [[ -f "$OUT/tour_released/tour_released.mp4" ]]; then
        A_CLIP="$OUT/tour_adapted/tour_adapted.mp4"; B_CLIP="$OUT/tour_released/tour_released.mp4"
        shorter="$(python3 - "$A_CLIP" "$B_CLIP" <<'PYDUR'
import subprocess, sys, json
def dur(p):
    out = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","json",p],
                         capture_output=True, text=True).stdout
    return float(json.loads(out or "{}").get("format",{}).get("duration",0) or 0)
print(f"{min(dur(sys.argv[1]), dur(sys.argv[2])):.2f}")
PYDUR
)"
        "$FFMPEG" -y -loglevel error -i "$A_CLIP" -t "$shorter" \
            -vf "scale=960:540:force_original_aspect_ratio=decrease,pad=960:1080:0:(oh-ih)/2:black,fps=$VIDEO_FPS,drawtext=fontfile=/usr/share/fonts/TTF/DejaVuSans.ttf:text='fine-tuned, arm mass randomised':x=18:y=26:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=6" \
            -an -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT/_09_left.mp4"
        "$FFMPEG" -y -loglevel error -i "$B_CLIP" -t "$shorter" \
            -vf "scale=960:540:force_original_aspect_ratio=decrease,pad=960:1080:0:(oh-ih)/2:black,fps=$VIDEO_FPS,drawtext=fontfile=/usr/share/fonts/TTF/DejaVuSans.ttf:text='released checkpoint, zero-shot':x=18:y=26:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=6" \
            -an -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT/_09_right.mp4"
        "$FFMPEG" -y -loglevel error -i "$OUT/_09_left.mp4" -i "$OUT/_09_right.mp4" \
            -filter_complex "[0:v][1:v]hstack=inputs=2[v]" -map "[v]" -an -c:v libx264 -crf 20 \
            -pix_fmt yuv420p -movflags +faststart "$OUT/09_released_vs_adapted.mp4"
        rm -f "$OUT/_09_left.mp4" "$OUT/_09_right.mp4"
    else
        say "09 skipped: no released tour clip yet"
    fi
    ;;
rawgate)
    # gate the RAW render half of a tour (it has the pose log, the tour log and the assembly record): this is where
    # the ROBOT FULLY VISIBLE check runs and where the per-clip visibility timeline is written
    dir="$OUT/${1:?rawgate needs a tour dir name}"
    clip="$dir/$(basename "$dir").mp4"
    [[ -s "$clip" ]] || { say "rawgate: no render at $clip"; exit 1; }
    $P scripts/host/clip_qa.py "$clip" --camera chase --poses "$dir/$(basename "$dir").poses.json" \
        --log "$dir/tour.npz" --assembly "$dir/$(basename "$dir").assembly.json" \
        --run-json "$dir/$(basename "$dir").json" --long --json "$dir/gate.json" || say "rawgate: HARD failure (see $dir/gate.json)"
    ;;
gate)
    [[ $# -ge 1 ]] || { say "gate needs at least one name"; exit 2; }
    rc=0
    for name in "$@"; do
        clip="$OUT/$name"
        [[ "$clip" == *.mp4 ]] || clip="${clip}.mp4"
        [[ -f "$clip" ]] || { say "gate: $clip missing"; rc=1; continue; }
        case "$name" in
            # composed clips (half-splits) and the scene renders that come from another pipeline have no pose log
            # of their own: media checks only. The raw tour renders are the ones the visibility gate runs on.
            00_*|02_*|03_*|04_*|05_*|06_*|07_*|08_*|09_*|10_*) gate_composed "$clip" || rc=1 ;;
            *) gate "$clip" "$(dirname "$clip")" || rc=1 ;;
        esac
    done
    exit $rc
    ;;
sweep)
    # Item 4: the command-speed sweep (physics only, no video). Step vs slew, 6 speeds, 3 seeds, adapted and released.
    # SWEEP_POLICIES lets the smoke test run one policy in a few seconds; the default is the full pair.
    # session 16: a cell that moves the robot kills the process after the first save on this stack, so a run can be
    # split into one process per speed (SWEEP_ONE_PER_PROCESS=1) - a crash then costs one cell, not the policy.
    sweep_speeds="${SWEEP_SPEEDS:-0.2,0.35,0.5,0.7,0.9,1.0}"
    if [[ "${SWEEP_ONE_PER_PROCESS:-0}" == "1" ]]; then
        for speed in ${sweep_speeds//,/ }; do
            for policy in ${SWEEP_POLICIES:-adapted released slow}; do
                case "$policy" in
                    released) models="$JEPLO" ;;
                    slow) models="${JEPLO_SLOW:-$DATA/s14slow}" ;;
                    *) models="$JEPLO_ADAPTED" ;;
                esac
                dir="$OUT/sweep_${policy}"; mkdir -p "$dir"
                $P scripts/s14_speed_sweep.py --scene "$SCENE" --start="$START,0" --policy "$policy" --models "$models" \
                    --speeds "$speed" --seeds "${SWEEP_SEEDS:-0,1,2}" --modes "${SWEEP_MODES:-step,slew}" \
                    --yaw-rates "${SWEEP_YAW_RATES:-0}" --seconds "${SWEEP_SECONDS:-20}" \
                    --out-dir "$dir" || { say "sweep $policy $speed m/s failed"; FAILED=1; }
            done
        done
        [[ "${FAILED:-0}" == "0" ]] || exit 1
        exit 0
    fi
    for policy in ${SWEEP_POLICIES:-adapted released slow}; do
        case "$policy" in
            released) models="$JEPLO" ;;
            slow) models="${JEPLO_SLOW:-$DATA/s14slow}" ;;
            *) models="$JEPLO_ADAPTED" ;;
        esac
        dir="$OUT/sweep_${policy}"; mkdir -p "$dir"
        $P scripts/s14_speed_sweep.py --scene "$SCENE" --start="$START,0" --policy "$policy" --models "$models" \
            --speeds "${SWEEP_SPEEDS:-0.2,0.35,0.5,0.7,0.9,1.0}" --seeds "${SWEEP_SEEDS:-0,1,2}" \
            --modes "${SWEEP_MODES:-step,slew}" --yaw-rates "${SWEEP_YAW_RATES:-0}" \
            --seconds "${SWEEP_SECONDS:-20}" --out-dir "$dir" || { say "sweep $policy failed"; FAILED=1; }
    done
    [[ "${FAILED:-0}" == "0" ]] || exit 1
    ;;
rot)
    # session 16 item 4a: in-place rotation drift, ONE cell per process with the faulthandler on (the last sweep
    # lost a cell to a silent process death, so a crash now costs one cell and leaves a cause on disk)
    mkdir -p "$OUT/rot"
    for policy in ${ROT_POLICIES:-adapted released slow}; do
        case "$policy" in
            released) models="$JEPLO" ;;
            slow) models="${JEPLO_SLOW:-$DATA/s14slow}" ;;
            *) models="$JEPLO_ADAPTED" ;;
        esac
        for rate in ${ROT_RATES:-0.5,1.0,2.0}; do
            env PYTHONFAULTHANDLER=1 timeout 1200 $P scripts/s16_rotation_drift.py --scene "$SCENE" \
                --start="${START},0" --policy "$policy" --models "$models" --rates "$rate" --revs "${ROT_REVS:-10}" \
                --seed "$SEED" --out-dir "$OUT/rot/$policy" \
                || { say "rotation drift $policy at $rate failed"; FAILED=1; }
        done
    done
    [[ "${FAILED:-0}" == "0" ]] || exit 1
    ;;
ppo_diag)
    # Item 5: the closed-loop dump (command into the observation by value), the plain-12-joint control, and the
    # height-scan controls. Physics only.
    dir="$OUT/ppo_diag"; mkdir -p "$dir"
    # PPO_MODES / PPO_STEPS let the smoke test cut this to one mode and a few steps; defaults are the full diagnosis
    for mode in ${PPO_MODES:-dump dump-go2}; do
        $P scripts/s14_ppo_diag.py --scene "$SCENE" --start="$START,0" --onnx "$PPO_ONNX" --mode "$mode" \
            --vx 0.5 --steps "${PPO_STEPS:-200}" --out-dir "$dir" --spec "$PPO_SPEC" \
            || { say "ppo_diag $mode failed"; FAILED=1; }
    done
    [[ "${FAILED:-0}" == "0" ]] || exit 1
    ;;
routes)
    # Item 3: five routes through DIFFERENT rooms from the occupancy grid (the house asset keeps its real scale).
    $P scripts/host/route_plan.py --occupancy "$SCENE_DIR/occupancy.npz" --start="$START" \
        --out-prefix "$OUT/route" --count "${ROUTES:-5}" || { say "route planning failed"; exit 1; }
    ;;
floor_ab)
    # Item 3: open-floor straight test, adapted vs released, low and high speed (physics only, no video)
    for policy in adapted released; do
        models="$JEPLO_ADAPTED"; [[ "$policy" == released ]] && models="$JEPLO"
        for speed in low high; do
            dir="$OUT/floor_${policy}_${speed}"; mkdir -p "$dir"
            $P scripts/open_floor_mass_test.py --scene "$SCENE" --start="$START,0" --models "$models" \
                --seed "$SEED" --distance-m 8 --out "$dir" || say "floor $policy $speed failed"
            npz="$(find "$dir" -name '*.npz' | head -1)"
            [[ -n "$npz" ]] && $P scripts/host/thrash_analysis.py --tour "$npz" --out "$dir/thrash.json" || true
        done
    done
    ;;
pickplace)
    dir="$OUT/pickplace"; mkdir -p "$dir"
    $P scripts/scene_arm_grasp.py --scene "$SCENE" --out-dir "$dir" --seconds "${PICK_SECONDS:-16}" \
        --resolution 1920x1080 \
        --start="${START},0,0" --place-offset 0.0,0.30 || { say "pick and place failed"; exit 1; }
    [[ -f "$dir/grasp_closeup.mp4" || -f "$dir/grasp_chase.mp4" || -f "$dir/grasp.mp4" ]] || { say "no grasp video produced"; exit 1; }
    if [[ -f "$dir/grasp_closeup.mp4" ]]; then
        cp "$dir/grasp_closeup.mp4" "$OUT/10_pick_and_place_in_house.mp4"
        say "10_pick_and_place_in_house.mp4 from grasp_closeup"
    elif [[ -f "$dir/grasp_chase.mp4" ]]; then
        cp "$dir/grasp_chase.mp4" "$OUT/10_pick_and_place_in_house.mp4"
        say "10_pick_and_place_in_house.mp4 from grasp_chase"
    fi
    ;;
clips_s16)
    # session 16 item 9: assemble the numbered clips that are not compose outputs (raw cutaway, pick-and-place,
    # the loop route), then gate every one of them. Only finished files are copied; a missing source is reported.
    best=""
    for d in $(ls -d "$OUT"/pickplace/attempt_* 2>/dev/null | sort); do
        if python3 -c "import json,sys; sys.exit(0 if json.load(open('$d/grasp.json')).get('success') else 1)" 2>/dev/null; then
            best="$d"; break
        fi
    done
    [[ -n "$best" ]] && for v in "$best"/grasp_closeup.mp4 "$best"/grasp_chase.mp4 "$best"/grasp.mp4; do
        if [[ -s "$v" ]]; then cp "$v" "$OUT/05_pick_and_place.mp4"; break; fi
    done
    [[ -s "$OUT/tour_dollhouse/tour_dollhouse.mp4" ]] && cp "$OUT/tour_dollhouse/tour_dollhouse.mp4" "$OUT/08_dollhouse_cutaway.mp4"
    [[ -s "$OUT/tour_loop/tour_loop.mp4" ]] && cp "$OUT/tour_loop/tour_loop.mp4" "$OUT/04_house_loop_chase.mp4"
    ls -la "$OUT"/0*.mp4 2>/dev/null | tail -12 || true
    ;;
slam_both)
    # session 16 item 8: KISS-ICP and KISS-SLAM (loop closure) on one recorded route, ATE against ground truth,
    # with the quaternion order and the 0.35 m LiDAR mount stated in the report (the 4.55 m number was that bug).
    VENV="${SLAM_VENV:-$HOME/.venvs/s14slam}"
    ST="${SLAM_TOUR:-$OUT/tour_loop}"
    [[ -f "$ST/streams/lidar.npz" ]] || ST="$OUT/tour_s16_r2"
    mkdir -p "$OUT/slam"
    "$VENV/bin/python" scripts/host/slam_validate.py --lidar "$ST/streams/lidar.npz" --method both \
        --out "$OUT/slam/slam_both.json" || { say "slam_validate failed"; exit 1; }
    ;;
pickplace_n)
    # session 16 item 7: ten scripted attempts, one process each (a crash costs one attempt), success counted
    base="$OUT/pickplace"; mkdir -p "$base"
    ok=0; n=0
    for seed in 0 1 2 3 4 5 6 7 8 9; do
        dir="$base/attempt_$seed"; mkdir -p "$dir"
        timeout 900 $P scripts/scene_arm_grasp.py --scene "$SCENE" --out-dir "$dir" --seconds "${PICK_SECONDS:-14}" \
            --resolution 1920x1080 --seed "$seed" --start="${START},0,0" --place-offset 0.0,0.30 \
            --checkpoint "${PICK_CKPT:-$DATA/s12b/ppo/go2_ppo_payload_v1_candidate.pt}" \
            > "$dir/run.log" 2>&1 || say "attempt $seed failed"
        n=$((n + 1))
        if python3 -c "import json,sys; sys.exit(0 if json.load(open('$dir/grasp.json')).get('success') else 1)" 2>/dev/null; then
            ok=$((ok + 1))
        fi
    done
    python3 - "$base" "$ok" "$n" <<'PYPICK'
import json, sys, pathlib
base, ok, n = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
attempts = []
for d in sorted(base.glob("attempt_*")):
    f = d / "grasp.json"
    row = {"attempt": d.name}
    if f.is_file():
        data = json.loads(f.read_text())
        row.update({k: data.get(k) for k in ("success", "magic_grasp", "lifted", "placed", "stowed")})
    else:
        row["success"] = None
    attempts.append(row)
(base / "success.json").write_text(json.dumps({"attempts": n, "successes": ok,
                                               "success_rate": round(ok / max(n, 1), 3), "rows": attempts}, indent=2) + "\n")
print(f"[pickplace] {ok}/{n} scripted grasps succeeded")
PYPICK
    ;;
slam06)
    ensure_ffmpeg || { say "slam06 needs ffmpeg"; exit 1; }
    # 06: left = the final tour's render, right = the SLAM panel, both on the same clock (VIDEO_FPS)
    VENV="${SLAM_VENV:-$HOME/.venvs/s14slam}"
    # session 14: the SLAM chapter is built from the SLAM route's own recording (SLAM_TOUR), not a shared tour
    ST="${SLAM_TOUR:-$OUT/tour_adapted}"
    mkdir -p "$OUT/slam"
    "$VENV/bin/python" scripts/host/slam_validate.py --lidar "$ST/streams/lidar.npz" \
        --out "$OUT/slam/slam_adapted.json" --method kiss-icp || { say "slam_validate failed"; exit 1; }
    ATE=$(python3 -c "import json;print(json.load(open('$OUT/slam/slam_adapted.json'))['slam']['kiss-icp']['ate_rmse_m'])")
    "$VENV/bin/python" scripts/host/slam_map_panel.py --lidar "$ST/streams/lidar.npz" \
        --trajectories "$OUT/slam/slam_adapted_kiss-icp_trajectory.npz" --ate "$ATE" --size 960x1080 \
        --sync-fps "$VIDEO_FPS" --out-video "$OUT/slam/panel.mp4" || { say "panel failed"; exit 1; }
    DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT/slam/panel.mp4")
    ffmpeg -y -v error -i "$ST/$(basename "$ST").mp4" -t "$DUR" \
        -vf "scale=960:1080:force_original_aspect_ratio=increase,crop=960:1080,fps=$VIDEO_FPS" \
        -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT/slam/render_half.mp4" || exit 1
    python3 scripts/compose_half_split.py --left "$OUT/slam/render_half.mp4" --right "$OUT/slam/panel.mp4" \
        --left-text "Chase camera (render)" \
        --right-text "" \
        --out "$OUT/06_slam_map_building.mp4" || exit 1
    say "06_slam_map_building.mp4 written (ATE $ATE m)"
    ;;
parity)
    $P scripts/host/s14_obs_parity.py --scene "$SCENE" --spec "$DATA/s12b/ppo/obs_spec.json" \
        --out "$OUT/obs_parity.json" || say "observation parity check failed (see obs_parity.json)"
    ;;
slam)
    # CPU only: the venv lives beside the repo so a GPU job can run at the same time
    VENV="${SLAM_VENV:-$HOME/.venvs/s14slam}"
    "$VENV/bin/python" "$REPO/scripts/host/slam_validate.py" --lidar "$OUT/tour_adapted/streams/lidar.npz" \
        --out "$OUT/slam/slam_adapted.json" --method both || say "slam_validate failed"
    ;;
limiter)
    N="${N:-10}"
    for seed in $(seq 0 $((N - 1))); do
        for mode in off on; do
            dir="$OUT/limiter_${mode}_seed${seed}"; mkdir -p "$dir"
            extra=""; [[ "$mode" == on ]] && extra="--safety-limiter"
            # limiter_matrix.py reads <root>/<mode>_seed<N>/tour.json
            SEED="$seed" NO_VIDEO=1 tour jeplo "$JEPLO_ADAPTED" "${mode}_seed${seed}" "$ROUTE" 130 6 \
                --no-streams $extra || true
        done
    done
    python3 scripts/host/limiter_matrix.py "$OUT" --out "$OUT/limiter_ab.json" || true
    ;;
*)
    say "usage: s14_jobs.sh prep|probe|tour <kind>|compose|gate <name...>|floor_ab|limiter|pickplace|slam"
    exit 2
    ;;
esac
