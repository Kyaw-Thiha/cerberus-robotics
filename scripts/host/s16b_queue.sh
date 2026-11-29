#!/usr/bin/env bash
# Session 16 track B — the remaining work, detached and in priority order. Run ON the VM:
#   nohup bash scripts/host/s16b_queue.sh > ~/cerberus-data/s16b/queue.log 2>&1 &
#
# Order (owner's instruction, 2026-11-29):
#   1. obstacle course in the approved HOUSE fallback: build, sense proxies, perception check, stills,
#      evaluation with 10 attempts per element for the adapted AND the released policy;
#   2. the lightest commercial scene from the shortlist (measured), prepped, stilled, doored/roomed, smoke-toured;
#   3. one bounded attempt at the retail floor's exact merged scene (20 min cap), then done.
# Every job uploads its own artifacts to R2 s16/b/ as soon as it finishes, and appends + uploads the status file,
# so a dead network or a sleeping laptop changes nothing about what is on R2.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
DATA="${DATA:-$HOME/cerberus-data}"
OUT="$DATA/s16b"
PREFIX="s16/b"
STATUS="$OUT/status.md"
mkdir -p "$OUT"
cd "$REPO" || exit 1

say() { echo "[queue $(date -u +%H:%M:%S)] $*"; }
status() { echo "- $(date -u +%FT%TZ) $*" >> "$STATUS"; }

upload() {  # upload <local path> <r2 key>
    local path="$1" key="$2"
    [[ -e "$path" ]] || { say "upload skipped, missing: $path"; return 0; }
    S14_PREFIX="$PREFIX" bash scripts/host/s14_r2.sh "$path" "$key" >> "$OUT/upload.log" 2>&1 \
        && say "uploaded $path -> $PREFIX/$key" || say "UPLOAD FAILED $path"
}

LIMIT="${JOB_LIMIT_S:-1500}"
in_container() {  # in_container <log> <command>  -- every job is bounded; a stuck step is a FAILED step
    local log="$1"; shift
    timeout "$LIMIT" bash scripts/host/vm_container.sh "$*" >> "$log" 2>&1
    local rc=$?
    if [[ $rc -eq 124 ]]; then
        say "job hit the ${LIMIT}s limit, killing its container: $log"
        sudo docker ps -q | xargs -r sudo docker kill >/dev/null 2>&1
    fi
    return $rc
}

[[ -f "$STATUS" ]] || echo "# Track B job log (VM, detached queue)" > "$STATUS"

# ---------------------------------------------------------------- 1. HOUSE OBSTACLE COURSE
HOUSE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
COURSE=grscenes:living_room_course_usd
HOUSE_DIR="$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd"

say "1a build the course in the house"
status "job 1a: build course in the house (fallback per handoff)"
in_container "$OUT/j1a_build.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1 && \
  /workspace/isaaclab/isaaclab.sh -p scripts/host/build_obstacle_course.py --base-scene $HOUSE \
  --name living_room_course --origin 0.0,0.0 --heading 0.0 --auto-place --arrangement grid \
  --min-approach 0.10 --search-m 20 --box-len 0.6 --slalom-wall 0.6 --gap-wall 0.4"
COURSE_JSON="$DATA/scenes/grscenes/experiments/scenes/living_room_course_usd/course.json"
status "job 1a: $([[ -f $COURSE_JSON ]] && echo OK || echo FAILED)"
upload "$OUT/j1a_build.log" "logs/j1a_build.log"

if [[ -f "$COURSE_JSON" ]]; then
    python3 - "$COURSE_JSON" "$OUT/house_course_route.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
pts = d["route_waypoints_xy"]
json.dump([{"name": f"course_{i}", "stop_xy": [float(x), float(y)]} for i, (x, y) in enumerate(pts)],
          open(sys.argv[2], "w"), indent=1)
print("[queue] course route stops:", len(pts))
PY
    say "1b sense proxies for the course scene"
    status "job 1b: scan + floor proxy from the course scene (floor proxy max-height 0.45)"
    in_container "$OUT/j1b_proxy.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 && P='/workspace/isaaclab/isaaclab.sh -p' && \
      \$P scripts/build_scan_proxy.py --scene $COURSE --floor-z 0.0 --force && \
      \$P scripts/build_floor_proxy.py --scene $COURSE --floor-z 0.0 --max-height 0.45 --force && \
      \$P scripts/host/crop_scan_proxy.py --scene $COURSE --route-json /workspace/cerberus-data/s16b/house_course_route.json --margin 2.5"
    status "job 1b: proxies $([[ -f $DATA/scenes/grscenes/experiments/scenes/living_room_course_usd/height_floor.usd ]] && echo OK || echo FAILED)"
    upload "$OUT/j1b_proxy.log" "logs/j1b_proxy.log"

    say "1c perception check (policy ray pattern vs the two proxies)"
    status "job 1c: LiDAR/height-scan perception check for the course"
    LIMIT=600 in_container "$OUT/j1c_verify.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 && \
      /workspace/isaaclab/isaaclab.sh -p scripts/host/verify_course_perception.py --course $COURSE --base $HOUSE \
      --pose 0.0,0.0,0.0,0.0 --out /workspace/cerberus-data/s16b/verify_house_course.json"
    grep -E "\[verify\]" "$OUT/j1c_verify.log" >> "$STATUS" 2>/dev/null
    upload "$OUT/verify_house_course.json" "results/verify_house_course.json"
    upload "$OUT/j1c_verify.log" "logs/j1c_verify.log"

    say "1d stills of the course"
    status "job 1d: stills of the course scene"
    SPAWN=$(python3 - "$COURSE_JSON" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
e = d["course"]["elements"][0]
print(f'{e["entry_xy"][0]:.2f},{e["entry_xy"][1]:.2f},0.0')
PY
)
    LIMIT=900 in_container "$OUT/j1d_stills.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 && \
      /workspace/isaaclab/isaaclab.sh -p scripts/scene_stills.py --scene $COURSE --spawn="$SPAWN" --views 3 \
      --resolution 1280x720 --out-dir /workspace/cerberus-data/s16b/stills/house_course --mdl"
    status "job 1d: stills $(ls "$OUT"/stills/house_course/*.png 2>/dev/null | wc -l) png"
    upload "$OUT/stills/house_course" "stills/house_course"
    upload "$OUT/j1d_stills.log" "logs/j1d_stills.log"

    for policy in adapted released; do
        case "$policy" in
            adapted) MODELS=/workspace/cerberus-data/s12b/jeplo/adapted_onnx ;;
            released) MODELS=/workspace/cerberus/third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported ;;
        esac
        say "1e course evaluation — $policy"
        status "job 1e: course evaluation ($policy), 10 attempts per element"
        in_container "$OUT/j1e_eval_$policy.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1 && \
          /workspace/isaaclab/isaaclab.sh -p scripts/host/course_eval.py --headless --scene $COURSE --models $MODELS \
          --label $policy --attempts 10 --max-seconds 20 --out /workspace/cerberus-data/s16b/course_eval_$policy.json"
        grep -E "\[course\] .*(success|REACHED|FELL|STUCK)" "$OUT/j1e_eval_$policy.log" | tail -8 >> "$STATUS" 2>/dev/null
        status "job 1e: $policy result $([[ -f $OUT/course_eval_$policy.json ]] && echo OK || echo FAILED)"
        upload "$OUT/course_eval_$policy.json" "results/course_eval_$policy.json"
        upload "$OUT/j1e_eval_$policy.log" "logs/j1e_eval_$policy.log"
    done
    # the stills and the eval logs are what the local folder needs; keep them together under one key too
    upload "$COURSE_JSON" "course/house_course.json"
fi
upload "$STATUS" "status/b.md"

# ---------------------------------------------------------------- 2. LIGHTEST COMMERCIAL SCENE
say "2a measure scene weight for the six shortlisted commercial scenes"
status "job 2a: measure triangles + mesh prims for the shortlist"
cat > "$OUT/measure_weights.py" <<'PY'
import json, sys
sys.path.insert(0, "/workspace/cerberus")
from pxr import Usd, UsdGeom
from common.cerberus_worlds.arena_assets import find_scene
ids = sys.argv[1:]
rows = []
for sid in ids:
    try:
        scene = find_scene(sid)
        stage = Usd.Stage.Open(str(scene.usd_path))
        prims = tris = verts = 0
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                prims += 1
                counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
                pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if counts:
                    tris += sum(max(0, int(c) - 2) for c in counts)
                if pts:
                    verts += len(pts)
        rows.append({"scene_id": sid.split(":")[-1], "mesh_prims": prims, "triangles": tris, "vertices": verts})
        print(json.dumps(rows[-1]), flush=True)
    except Exception as exc:
        print(f"[weights] {sid}: FAILED {exc}", flush=True)
json.dump(rows, open("/workspace/cerberus-data/s16b/scene_weights.json", "w"), indent=1)
PY
# the measuring script must live inside the mounted repo, not in DATA
cp "$OUT/measure_weights.py" "$REPO/scripts/host/measure_scene_weight.py"
LIMIT=600 in_container "$OUT/j2a_weights.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 && \
  /workspace/isaaclab/isaaclab.sh -p scripts/host/measure_scene_weight.py \
  grscenes:MWF4WLIKTIFZIAABAAAAAEA8_usd grscenes:MV7J6NIKTKJZ2AABAAAAAAA8_usd \
  grscenes:MWF4WLIKTIFZIAABAAAAADY8_usd grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd \
  grscenes:MV5M25QKTKJZ2AABAAAAAAQ8_usd grscenes:MVSGSAIKTKJ66AABAAAAAEA8_usd"
grep -E "^\{" "$OUT/j2a_weights.log" >> "$STATUS" 2>/dev/null
status "job 2a: weights $([[ -f $OUT/scene_weights.json ]] && echo OK || echo FAILED)"
upload "$OUT/scene_weights.json" "results/scene_weights.json"
upload "$OUT/j2a_weights.log" "logs/j2a_weights.log"
upload "$STATUS" "status/b.md"

# pick: lightest with >= 1.0 m p90 aisle in the screen report; fall back to the lightest overall
LIGHT=$(python3 - <<'PY'
import json, os
w = json.load(open("/home/ubuntu/cerberus-data/s16b/scene_weights.json")) if os.path.exists("/home/ubuntu/cerberus-data/s16b/scene_weights.json") else []
scr = json.load(open("/home/ubuntu/cerberus-data/s16b/screen/screen.json"))
ok = [r for r in w if scr["scenes"].get(r["scene_id"], {}).get("aisle_p90_m", 0) >= 1.0]
pool = ok or w
pool.sort(key=lambda r: r["triangles"])
print("grscenes:" + pool[0]["scene_id"] if pool else "")
PY
)
say "2b lightest qualifying commercial scene: ${LIGHT:-none}"
status "job 2b: chosen light scene = ${LIGHT:-none}"

if [[ -n "$LIGHT" && "$LIGHT" != "grscenes:" ]]; then
    NAME="${LIGHT#grscenes:}"
    SCENE_DIR="$DATA/scenes/grscenes/commercial/scenes/$NAME"
    say "2c prep $NAME (materials, doors, grid, proxies, footprint)"
    status "job 2c: prep $NAME"
    in_container "$OUT/j2c_prep.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1 && \
      OUT=/workspace/cerberus-data/s16b/light SCENE=$LIGHT SCENE_DIR=/workspace/cerberus-data/scenes/grscenes/commercial/scenes/$NAME \
      LIGHT_SCALE=0.30 bash scripts/host/s14_jobs.sh prep"
    status "job 2c: prep $([[ -f $SCENE_DIR/occupancy.npz ]] && echo OK || echo FAILED)"
    upload "$OUT/j2c_prep.log" "logs/j2c_prep_$NAME.log"
    upload "$OUT/light/occupancy" "screen/light_$NAME"

    say "2d doors.yaml + rooms.yaml"
    status "job 2d: doors/rooms for $NAME"
    in_container "$OUT/j2d_dr.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 && P='/workspace/isaaclab/isaaclab.sh -p' && \
      \$P scripts/host/extract_doors.py --scene $LIGHT; \$P scripts/host/extract_rooms.py --scene $LIGHT --neck 1.2"
    upload "$SCENE_DIR/doors.yaml" "scenes/${NAME}_doors.yaml"
    upload "$SCENE_DIR/rooms.yaml" "scenes/${NAME}_rooms.yaml"
    upload "$OUT/j2d_dr.log" "logs/j2d_doors_$NAME.log"

    say "2e stills"
    status "job 2e: stills for $NAME"
    SPAWN=$(python3 - "$OUT/screen/screen.json" "$NAME" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["scenes"].get(sys.argv[2], {})
s = (d.get("spawns") or [{"x": 0.0, "y": 0.0}])[0]
print(f'{s["x"]:.2f},{s["y"]:.2f},0.0')
PY
)
    LIMIT=900 in_container "$OUT/j2e_stills.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 && \
      /workspace/isaaclab/isaaclab.sh -p scripts/scene_stills.py --scene $LIGHT --spawn="$SPAWN" --views 3 \
      --resolution 1280x720 --out-dir /workspace/cerberus-data/s16b/stills/light_$NAME --mdl"
    upload "$OUT/stills/light_$NAME" "stills/light_$NAME"
    upload "$OUT/j2e_stills.log" "logs/j2e_stills_$NAME.log"

    say "2f smoke tour"
    status "job 2f: smoke tour on $NAME"
    in_container "$OUT/j2f_tour.log" "cd /workspace/cerberus && export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1 && \
      OUT=/workspace/cerberus-data/s16b/light SCENE=$LIGHT SCENE_DIR=$SCENE_DIR START=${SPAWN%,*} \
      bash scripts/host/s14_jobs.sh tour adapted"
    grep -E "stops=|\[audit\]|penetrating_steps" "$OUT/j2f_tour.log" | tail -10 >> "$STATUS" 2>/dev/null
    status "job 2f: tour $([[ -f $OUT/light/tour_adapted/tour.npz ]] && echo OK || echo FAILED)"
    upload "$OUT/light/tour_adapted" "tours/light_$NAME/tour_adapted"
    upload "$OUT/j2f_tour.log" "logs/j2f_tour_$NAME.log"
fi
upload "$STATUS" "status/b.md"

# ---------------------------------------------------------------- 3. ONE BOUNDED RETAIL-FLOOR ATTEMPT
say "3 retail floor, exact merged scene, 20 minute cap"
status "job 3: retail floor exact merged scene, 20 min cap"
timeout 1200 bash scripts/host/vm_container.sh "cd /workspace/cerberus && export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1 && \
  /workspace/isaaclab/isaaclab.sh -p scripts/host/course_eval.py --headless --scene grscenes:retail_course_exact_usd \
  --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --label adapted --attempts 10 --max-seconds 20 \
  --out /workspace/cerberus-data/s16b/course_eval_retail_exact.json" > "$OUT/j3_retail.log" 2>&1
status "job 3: retail exact merged scene $([[ -f $OUT/course_eval_retail_exact.json ]] && echo OK || echo 'FAILED/abandoned')"
grep -E "PhysX error|Too many child|BV4|\[course\]" "$OUT/j3_retail.log" | tail -6 >> "$STATUS" 2>/dev/null
upload "$OUT/j3_retail.log" "logs/j3_retail_exact.log"
upload "$OUT/course_eval_retail_exact.json" "results/course_eval_retail_exact.json"
upload "$STATUS" "status/b.md"

say "ALL JOBS DONE"
status "ALL JOBS DONE"
upload "$STATUS" "status/b.md"
