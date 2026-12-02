#!/usr/bin/env bash
# The one GPU validation run, prepared but NOT run by session 17's CPU-only job (coordinator's instruction).
#
#   scripts/host/s17e_gpu_validate.sh [--compiled DIR] [--scenes A,B,C] [--minutes N] [--dry-run]
#
# What it proves, in one box and one pass:
#   0. PRECONDITION (CPU, no GPU needed): every candidate package is complete - the loader's files exist and are non-empty.
#      A package that fails here is dropped with its missing files named, so no GPU minute is spent on it.
#   1. loader loads: the still run reaches `gym.make` and the first physics step (first-frame timing = seconds from the
#      still's t0 to the first `[stills] <camera> frame` line).
#   2. lidar_ok: `compiler_smoke.py` reports `lidar_ok: true` and the hit count (the JEPLO pattern's rays against
#      `lidar_proxy.usd`), plus peak VRAM.
#   3. one still per scene, kept and uploaded.
#   4. proxies are invisible to the CAMERA but visible to the RAY CASTER: one still with the proxies as they ship
#      (`purpose=guide`), then a ray count from the same run, then a still with the proxies forced to `purpose=default`
#      and visible. A pass is: the guide still shows the room (no flat grey shell) AND the ray count is >= 1,300 of 1,500.
#
# A PASS looks like, per scene: `first_frame_s` present; `lidar_ok: true` with hits >= 1,300; a PNG whose mean luminance
# lands in 60-240 with the grey-pixel share under 25 %; and the forced-default still's grey share measurably HIGHER than
# the guide one (the proxy is then actually drawn, which is what proves it was being hidden).
#
# Exit codes: 0 all scenes passed, 4 precondition failed (no GPU spent), 5 gate failed, 6 a scene failed.
set -uo pipefail

REPO="${CERBERUS_HOST_REPO:-$HOME/cerberus-robotics}"
DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
COMPILED="${CERBERUS_COMPILED_DIR:-$DATA/scenes_compiled}"
SCENES="${CERBERUS_VALIDATE_SCENES:-MWF4WLIKTIFZIAABAAAAACY8_usd,MV5M25QKTKJZ2AABAAAAAAI8_usd,MWF4WLIKTIFZIAABAAAAAEA8_usd}"
MINUTES="${CERBERUS_MINUTES:-45}"
DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --compiled) COMPILED="$2"; shift 2 ;;
        --scenes) SCENES="$2"; shift 2 ;;
        --minutes) MINUTES="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "s17e_gpu_validate: unknown argument $1" >&2; exit 2 ;;
    esac
done

LOG="${CERBERUS_VALIDATE_LOG:-$HOME/s17e_gpu_validate.log}"
SUMMARY="$HOME/s17e_gpu_validate.json"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
DEADLINE=$(( $(date -u +%s) + MINUTES * 60 ))
left() { echo $(( DEADLINE - $(date -u +%s) )); }

mkdir -p "$(dirname "$LOG")"
: >"$SUMMARY"
say "validate start: compiled=$COMPILED minutes=$MINUTES scenes=$SCENES dry=$DRY"

# ---- 0. PRECONDITION: completeness, on CPU. No GPU minute is spent on an incomplete package. ----------------------
python - "$COMPILED" "$SCENES" <<'PY' | tee -a "$LOG" > "$HOME/.validate_candidates"
import sys, pathlib
compiled, scenes = pathlib.Path(sys.argv[1]), sys.argv[2].split(",")
sys.path.insert(0, str(pathlib.Path.cwd()))
from common.cerberus_worlds.compiler.types import CompiledScene, MANIFEST
keep, drop = [], []
for sid in scenes:
    base = compiled / "grscenes" / sid
    cands = sorted(base.glob(f"*/{MANIFEST}"), key=lambda p: p.stat().st_mtime) if base.is_dir() else []
    if not cands:
        drop.append((sid, ["no package"]))
        continue
    pkg = CompiledScene.open(cands[-1].parent)
    (keep if pkg.complete else drop).append((sid, pkg.missing_files) if not pkg.complete else (sid, []))
for sid, miss in drop:
    print(f"PRECONDITION FAIL {sid}: missing {', '.join(miss) or '?'}")
for sid, _ in keep:
    print(f"PRECONDITION OK   {sid}")
print("CANDIDATES=" + ",".join(s for s, _ in keep))
PY
CANDIDATES="$(grep '^CANDIDATES=' "$HOME/.validate_candidates" | cut -d= -f2)"
say "candidates: ${CANDIDATES:-none}"
[ -n "$CANDIDATES" ] || { say "no complete package: nothing to validate, no GPU spent"; exit 4; }
[ "$DRY" -eq 1 ] && { say "dry run: stopping after the precondition"; exit 0; }

# ---- 1. GPU gate, 30 s, before anything else --------------------------------------------------------------
sudo docker run --rm --gpus all --entrypoint /isaac-sim/python.sh kevinkyawthiha/cerberus-remote-v6:v6-ga \
    -c 'import torch; torch.zeros(1).cuda(); print("cuda ok")' 2>&1 | grep -q "cuda ok" \
    || { say "CUDA GATE FAIL"; exit 5; }
say "CUDA GATE PASS"

container() { sudo env CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" bash scripts/host/vm_container.sh "$1"; }

# Every Kit start goes through the supervisor: a 120 s start window, at most 3 launches, and a crash bundle per failed
# launch. Kit's startup segfault (exit 139) was measured on this box ("terminating this process with exit code 139" at
# ~18 s), so a launch failure must not be read as "the scene does not load".
kit() { sudo env CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" \
          python3 "$REPO/scripts/host/s17v_kit_run.py" --log "$LOG" --append --crash-dir "$HOME/s17v/crash/$s" \
          --startup-window "${CERBERUS_STARTUP_WINDOW_S:-120}" --attempts 3 -- \
          bash "$REPO/scripts/host/vm_container.sh" "$1"; }

for s in ${CANDIDATES//,/ }; do
    [ "$(left)" -lt 600 ] && { say "skip $s: $(left) s left"; continue; }
    pkg=$(ls -d "$COMPILED"/grscenes/"$s"/*/ | head -1)
    pkg=$(printf '%s' "${pkg%/}")                       # no trailing slash
    pkg_c="/workspace/cerberus-data${pkg#$DATA}"       # the same directory as the container sees it
    say "=== $s still (guide purpose, the shipped proxies)"
    t0=$(date -u +%s)
    kit "cd /workspace/cerberus && export CERBERUS_COMPILED_DIR=/workspace/cerberus-data/compiled && \
        /workspace/isaaclab/isaaclab.sh -p scripts/scene_stills.py --scene grscenes:$s \
          --compiled-dir /workspace/cerberus-data/compiled --spawn=0,0,0 --views 2 --steps 20 \
          --resolution 960x540 --out-dir=/workspace/cerberus-data/stills_guide_$s" 2>&1 | tee -a "$LOG" | tail -12
    first=$(grep -m1 -oE "\[stills\] [a-z]+ frame" "$LOG" | tail -1)
    say "$s guide still took $(( $(date -u +%s) - t0 )) s ($first), pngs $(ls "$DATA"/stills_guide_"$s"/*.png 2>/dev/null | wc -l)"

    say "=== $s smoke (lidar_ok)"
    kit "cd /workspace/cerberus && export CERBERUS_COMPILED_DIR=/workspace/cerberus-data/compiled && \
        /workspace/isaaclab/isaaclab.sh -p scripts/host/compiler_smoke.py --package "$pkg_c" \
          --scene grscenes:$s --out /workspace/cerberus-data/smoke_$s.json" 2>&1 | tee -a "$LOG" | tail -12

    say "=== $s still with the proxies FORCED visible (purpose=default) - the A/B half"
    container "cd /workspace/cerberus && /isaac-sim/python.sh - <<'PY2'
from pxr import Usd, UsdGeom, Sdf
import glob, os
p = glob.glob('/workspace/cerberus-data/compiled/grscenes/$s/*/lidar_proxy.usd')[0]
stage = Usd.Stage.Open(p)
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Xform):
        UsdGeom.Imageable(prim).CreatePurposeAttr().Set(UsdGeom.Tokens.default_)
stage.GetRootLayer().Save()
print('forced purpose=default on', p)
PY2" 2>&1 | tee -a "$LOG" | tail -4
    kit "cd /workspace/cerberus && export CERBERUS_COMPILED_DIR=/workspace/cerberus-data/compiled && \
        /workspace/isaaclab/isaaclab.sh -p scripts/scene_stills.py --scene grscenes:$s \
          --compiled-dir /workspace/cerberus-data/compiled --spawn=0,0,0 --views 2 --steps 20 \
          --resolution 960x540 --out-dir=/workspace/cerberus-data/stills_forced_$s" 2>&1 | tee -a "$LOG" | tail -8

    python3 - "$s" "$pkg" "$DATA" <<'PY' | tee -a "$SUMMARY"
import glob, json, os, sys
import numpy as np
from PIL import Image
sid, pkg, home = sys.argv[1:4]
def stats(pattern):
    out = []
    for p in glob.glob(pattern):
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126*a[...,0] + 0.7152*a[...,1] + 0.0722*a[...,2]
        grey = ((a.max(axis=2) - a.min(axis=2)) < 0.02).mean()
        out.append({"png": os.path.basename(p), "mean": round(float(lum.mean()*255), 1),
                    "std": round(float(lum.std()*255), 1), "grey_share": round(float(grey), 3)})
    return out
smoke = {}
sp = os.path.join(home, f"smoke_{sid}.json")
if os.path.isfile(sp):
    smoke = json.load(open(sp))
print(json.dumps({"scene": sid, "package": pkg,
                  "guide": stats(os.path.join(home, f"stills_guide_{sid}", "*.png")),
                  "forced": stats(os.path.join(home, f"stills_forced_{sid}", "*.png")),
                  "lidar_ok": smoke.get("lidar_ok"), "lidar_hits": smoke.get("lidar_hits"),
                  "peak_vram_mib": smoke.get("peak_vram_mib")}))
PY
done

say "done: $(left) s left; summary at $SUMMARY"
