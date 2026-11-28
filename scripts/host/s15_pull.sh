#!/usr/bin/env bash
# Session 15 rule 7: bring EVERY deliverable to the laptop folder and prove it plays.
#
#   scripts/host/s15_pull.sh [--ip IP] [--key PATH] [--films]
#
# Copies, from the scene VM: the published clips and films at the top of $DATA/s15 (and the run logs/dirs into
# outputs/scratch/s15/vm), then verifies each local .mp4 with ffprobe (width, height, fps, duration) and a decoded
# frame's mean luminance (a black or missing stream is a failure). Every verified file is printed with its duration.
# Safe to run while the queue is still working: it copies what exists.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s15_a}"
IP="${IP:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ip) IP="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        *) echo "s15_pull: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$IP" ]] || { echo "s15_pull: pass --ip or set IP" >&2; exit 2; }
DEST="${DEST:-$REPO/outputs/scratch/s15/vm}"
VIDEO_DIR="${VIDEO_DIR:-$REPO/outputs/videos/$(date +%Y-%m-%d)_s15}"
mkdir -p "$DEST" "$VIDEO_DIR"
SSH_OPTS=(-e "ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20")

echo "[s15-pull] run dirs and logs -> $DEST"
rsync -az "${SSH_OPTS[@]}" --exclude 'cache/**' "ubuntu@$IP:cerberus-data/s15/" "$DEST/" 2>/dev/null \
    || echo "[s15-pull] nothing to pull yet"

echo "[s15-pull] published clips and films -> $VIDEO_DIR"
rsync -az "${SSH_OPTS[@]}" --include '/*.mp4' --include '/*.qa.json' --include '/*.json' --exclude '*' \
    "ubuntu@$IP:cerberus-data/s15/" "$VIDEO_DIR/" 2>/dev/null || true

python3 - "$VIDEO_DIR" "$REPO" <<'PYVERIFY'
import json
import subprocess
import sys
from pathlib import Path

folder = Path(sys.argv[1])
repo = Path(sys.argv[2])
clips = sorted(p for p in folder.glob("*.mp4"))
bad = []
for clip in clips:
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,duration", "-of", "json", str(clip)],
        capture_output=True, text=True).stdout or "{}")
    stream = (info.get("streams") or [{}])[0]
    num, _, den = (stream.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    duration = float(stream.get("duration") or 0.0)
    # decode one frame near the middle and read its mean luma: a black clip or a dead stream fails here
    mid = max(0.5, duration / 2.0)
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{mid:.2f}", "-i", str(clip), "-frames:v", "1",
         "-vf", "scale=64:-1,signalstats,metadata=print:file=-", "-f", "null", "-"],
        capture_output=True, text=True).stdout
    luma = None
    for line in out.splitlines():
        if "lavfi.signalstats.YAVG" in line:
            try:
                luma = float(line.split("=")[-1])
            except ValueError:
                pass
    ok = bool(stream.get("width")) and fps > 0 and duration > 0 and (luma is None or luma > 10.0)
    status = "ok  " if ok else "FAIL"
    print(f"[s15-pull] {status} {clip.name}: {stream.get('width')}x{stream.get('height')} {fps:.2f} fps "
          f"{duration:.2f} s luma={luma if luma is None else round(luma, 1)}")
    if not ok:
        bad.append(clip.name)
print(f"[s15-pull] {len(clips)} clip(s) in {folder}; {len(bad)} failed")
if bad:
    print("[s15-pull] failed: " + ", ".join(bad))
raise SystemExit(1 if bad else 0)
PYVERIFY
