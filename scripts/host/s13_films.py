#!/usr/bin/env python3
"""Session 13: build BOTH showcase films from whatever is in the clip folder, and keep NOTES.md honest.

  python3 scripts/host/s13_films.py --folder outputs/videos/2026-11-27_s13 [--no-build]

* ``00_cerberus_showcase.mp4`` (60-90 s): title, the best gated tour, released-vs-adapted, the SLAM panel, pick and
  place, a results card, a closing montage -- each chapter used only if its clip is present.
* ``00_cerberus_showcase_extended.mp4`` (3-4 min): one chapter per feature in the handoff's order, a different tour
  segment per chapter, and the stack diagram in every lower third with that chapter's module highlighted.

The handoff names ``quadruped_end_to_end_stack.png`` as the diagram base; it is not in this repository (searched
case-insensitively across the tree), so the diagram is drawn here instead of pretending that file exists. NOTES.md
says so.

A missing clip is left out and listed in NOTES.md; no older footage is ever substituted. The one-line rebuild command
is written into NOTES.md.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "host"))

MODULES = ["sim", "streams", "SLAM", "plan", "JEPLO/PPO", "limiter", "arm", "render", "gate"]
WIDTH, HEIGHT = 1920, 1080
LOWER_H = 118

CAPTIONS = {
    "01_ppo_house_tour": "PPO trained by us: legs-only, arm as a randomised payload, deployed on the fused body; "
                        "one run",
    "02_adapted_chase_map": "JEPLO fine-tuned in our simulation with the arm mass randomised | map: ground truth",
    "03_adapted_chase_lidar": "JEPLO fine-tuned in our simulation with the arm mass randomised | right: the 25x60 "
                              "depth image JEPLO senses (simulated 32-beam LiDAR, 0-2 m)",
    "04_ppo_vs_jeplo": "PPO (ours) vs JEPLO fine-tuned, same route and seed, N=1 each",
    "06_slam_map_building": "SLAM on the recorded simulated LiDAR/IMU stream, time-aligned; one run",
    "07_limiter_ab": "Safety limiter on/off, N=10 seeds each; penetrations and falls counted",
    "09_released_vs_adapted": "Left: fine-tuned in our simulation, arm mass randomised. Right: released checkpoint, "
                              "zero-shot",
    "10_pick_and_place_in_house": "Scripted, ground-truth object pose",
    "11_ros2_graph_live": "ROS 2 node graph and topic rates captured during a tour",
    "12_replan_around_blocker": "Planner replanning around a blocker",
}

# (clip, start, duration, module, caption override)
SHORT = [
    ("02_adapted_chase_map", 2.0, 22.0, "JEPLO/PPO", None),
    ("09_released_vs_adapted", 2.0, 20.0, "JEPLO/PPO", None),
    ("06_slam_map_building", 0.0, 15.0, "SLAM", None),
    ("10_pick_and_place_in_house", 0.0, 15.0, "arm", None),
]
EXTENDED = [
    ("02_adapted_chase_map", 2.0, 20.0, "JEPLO/PPO", None),
    ("01_ppo_house_tour", 1.0, 18.0, "JEPLO/PPO", None),
    ("09_released_vs_adapted", 1.0, 20.0, "JEPLO/PPO", None),
    ("02_adapted_chase_map", 12.0, 16.0, "plan", "Occupancy map and the planner's hull-checked path"),
    ("03_adapted_chase_lidar", 3.0, 16.0, "streams", None),
    ("06_slam_map_building", 0.0, 20.0, "SLAM", None),
    ("07_limiter_ab", 0.0, 14.0, "limiter", None),
    ("10_pick_and_place_in_house", 0.0, 18.0, "arm", None),
    ("11_ros2_graph_live", 0.0, 12.0, "sim", None),
    ("12_replan_around_blocker", 0.0, 12.0, "plan", None),
]


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {' '.join(cmd[:8])}\n{result.stderr[-1200:]}")


def font(size: int):
    from PIL import ImageFont

    for path in ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def probe_duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=False).stdout
    try:
        return float(json.loads(out or "{}").get("format", {}).get("duration", 0.0) or 0.0)
    except ValueError:
        return 0.0


def stack_strip(module: str, caption: str, out_png: Path) -> Path:
    """The 1920x118 lower third: the stack as chips, this chapter's module highlighted, the caption under it."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (WIDTH, LOWER_H), (8, 9, 12, 214))
    draw = ImageDraw.Draw(image)
    small, text_font = font(17), font(21)
    x = 24
    for name in MODULES:
        hot = name == module
        w = int(draw.textlength(name, font=small)) + 18
        draw.rounded_rectangle([x, 8, x + w, 34], radius=6,
                               fill=(212, 120, 42) if hot else (36, 40, 48),
                               outline=(240, 190, 120) if hot else (70, 76, 88))
        draw.text((x + 9, 12), name, font=small, fill=(255, 255, 255) if hot else (190, 195, 205))
        x += w + 8
        if x > WIDTH - 120:
            break
    draw.text((24, 74), caption, font=text_font, fill=(240, 242, 246))
    image.save(out_png)
    return out_png


def stack_frame(out_png: Path) -> Path:
    """The opening stack diagram at full frame."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT), (10, 12, 16))
    draw = ImageDraw.Draw(image)
    draw.text((80, 70), "Cerberus: Go2 + ARX5 in a simulated household", font=font(54), fill=(238, 240, 244))
    draw.text((80, 140), "scene and physics  >  sensors and streams  >  policies  >  planner and safety  >  arm  >  "
                         "render  >  gate  >  clip", font=font(24), fill=(150, 158, 172))
    rows = [
        ("sim", "Isaac Sim 6.2 + Isaac Lab 3.0, GRScenes home, PhysX"),
        ("streams", "32-beam LiDAR 10 Hz, IMU 200 Hz, ground truth, camera"),
        ("SLAM", "KISS-ICP / KISS-SLAM on the recorded streams"),
        ("plan", "occupancy grid, A*, hull-aware elastic-band repair"),
        ("JEPLO/PPO", "released and fine-tuned JEPLO (ONNX); PPO trained with the arm as payload"),
        ("limiter", "cruise cap + control-barrier safety limiter"),
        ("arm", "ARX5 scripted grasp, ground-truth object pose"),
        ("render", "live RTX chase camera, one camera per tour"),
        ("gate", "identity, assembly, ARM STOWED, exposure, path, penetration"),
    ]
    y = 196
    for name, detail in rows:
        draw.rounded_rectangle([80, y, 1840, y + 68], radius=10, fill=(22, 26, 33), outline=(52, 58, 70))
        draw.rounded_rectangle([96, y + 8, 96 + 240, y + 60], radius=8, fill=(38, 46, 58))
        draw.text((112, y + 14), name, font=font(24), fill=(235, 238, 243))
        draw.text((360, y + 16), detail, font=font(23), fill=(170, 178, 190))
        y += 80
    image.save(out_png)
    return out_png


def still_to_clip(png: Path, out_mp4: Path, seconds: float) -> Path:
    run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-t", f"{seconds:.2f}", "-r", "25",
         "-vf", f"scale={WIDTH}:{HEIGHT},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         str(out_mp4)])
    return out_mp4


def chapter_manifest(folder: Path, plan, work: Path, title: str, subtitle: str,
                     intro: Path | None = None) -> dict:
    chapters = []
    if intro is not None and intro.is_file():
        chapters.append({"clip": str(intro), "start": 0.0, "duration": probe_duration(intro),
                         "caption": "The stack: every chapter below is one module of this pipeline",
                         "lower_third": str(stack_strip("sim", "The stack: every chapter below is one module of this "
                                                              "pipeline", work / "lt_intro.png")),
                         "chapter": "stack", "module": "sim"})
    for index, (name, start, duration, module, caption_override) in enumerate(plan):
        clip = folder / f"{name}.mp4"
        if not clip.is_file():
            continue
        available = probe_duration(clip)
        if available <= 1.0:
            continue
        start = max(0.0, min(start, available - 1.0))
        duration = max(2.0, min(duration, available - start))
        caption = caption_override or CAPTIONS.get(name, name)
        strip = stack_strip(module, caption, work / f"lt_{index:02d}.png")
        chapters.append({"clip": str(clip), "start": start, "duration": duration, "caption": caption,
                         "lower_third": str(strip), "chapter": name, "module": module})
    return {"title": title, "subtitle": subtitle, "intro": str(intro), "chapters": chapters}


def build_film(spec: dict, out: Path, work: Path, *, teaser: Path | None = None, gif: Path | None = None) -> dict:
    manifest = work / f"{out.stem}_chapters.json"
    manifest.write_text(json.dumps(spec, indent=2) + "\n")
    cmd = [sys.executable, str(REPO / "scripts/host/build_showcase.py"), "--manifest", str(manifest),
           "--out", str(out), "--work", str(work / out.stem)]
    if teaser:
        cmd += ["--teaser", str(teaser)]
    if gif:
        cmd += ["--gif", str(gif)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"build_showcase failed for {out}:\n{result.stderr[-1500:]}")
    return {"out": str(out), "duration_s": round(probe_duration(out), 2), "chapters": len(spec["chapters"])}


def write_notes(folder: Path, present: list[str], missing: list[str], results: dict) -> Path:
    """NOTES.md: what is in the folder, what is not, and the one-line rebuild command."""
    lines = [
        "# Session 13 - clips and films",
        "",
        "Robot: the pipeline's canonical fused Go2 + ARX5 (arm stowed). House: GRScenes-100 home",
        "`MV7J6NIKTKJZ2AABAAAAADQ8_usd`, doors open, scene collision.",
        "",
        ("Labels: JEPLO adapted = **fine-tuned in our simulation with the arm mass randomised**; JEPLO released = "
         "**authors' released checkpoint, zero-shot**; PPO = **trained by us, legs-only with the arm as a randomised "
         "payload**; SLAM = **run on the recorded simulated LiDAR/IMU stream, time-aligned**; grasp = **scripted, "
         "ground-truth object pose**. N is stated on every comparison."),
        "",
        "## Clips present",
        "",
    ]
    lines += [f"- `{name}`" for name in present] or ["(none yet)"]
    lines += ["", "## Chapters left out (clip missing - no older footage is substituted)", ""]
    lines += [f"- `{name}`" for name in missing] or ["(none)"]
    lines += [
        "",
        "## Films",
        "",
        (f"- `00_cerberus_showcase.mp4`: {results.get('short', {}).get('duration_s', 0)} s, "
         f"{results.get('short', {}).get('chapters', 0)} chapters"),
        (f"- `00_cerberus_showcase_extended.mp4`: {results.get('extended', {}).get('duration_s', 0)} s, "
         f"{results.get('extended', {}).get('chapters', 0)} chapters"),
        "",
        ("The handoff names `quadruped_end_to_end_stack.png` as the stack-diagram base. That file is not in this "
         "repository (searched case-insensitively across the tree), so the opening diagram and the lower thirds are "
         "drawn by `scripts/host/s13_films.py`; nothing claims to be that image."),
        "",
        "## Rebuild both films from whatever is in this folder",
        "",
        "```",
        f"python3 scripts/host/s13_films.py --folder {folder}",
        "```",
    ]
    path = folder / "NOTES.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default=str(REPO / "outputs" / "videos" / "2026-11-27_s13"))
    parser.add_argument("--no-build", action="store_true", help="write the manifests and NOTES.md only")
    args = parser.parse_args(argv)
    folder = Path(args.folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    work = folder / "_build"
    work.mkdir(exist_ok=True)

    known = list(CAPTIONS)
    present = [n for n in known if (folder / f"{n}.mp4").is_file()]
    missing = [n for n in known if n not in present]

    intro_png = stack_frame(work / "stack.png")
    intro = still_to_clip(intro_png, work / "intro.mp4", 7.0)
    results_png = folder / "results.png"
    results_clip = still_to_clip(results_png, work / "results.mp4", 9.0) if results_png.is_file() else None

    plans = {"short": SHORT, "extended": EXTENDED}
    specs = {}
    for key, plan in plans.items():
        chapters = chapter_manifest(folder, plan, work, "Cerberus: Go2 + ARX5 in a simulated household",
                                    "session 13 clips", intro if key == "extended" else None)
        if results_clip and key == "short":
            chapters["chapters"].append({"clip": str(results_clip), "start": 0.0,
                                         "duration": min(9.0, probe_duration(results_clip)),
                                         "caption": "Session 13 results card", "chapter": "results", "module": "gate"})
        specs[key] = chapters
    (work / "chapters_short.json").write_text(json.dumps(specs["short"], indent=2) + "\n")
    (work / "chapters_extended.json").write_text(json.dumps(specs["extended"], indent=2) + "\n")

    results: dict = {}
    if not args.no_build:
        if specs["short"]["chapters"]:
            results["short"] = build_film(specs["short"], folder / "00_cerberus_showcase.mp4", work,
                                          teaser=folder / "00_cerberus_teaser.mp4",
                                          gif=folder / "00_cerberus_teaser.gif")
        if specs["extended"]["chapters"]:
            results["extended"] = build_film(specs["extended"], folder / "00_cerberus_showcase_extended.mp4", work)
    notes = write_notes(folder, present, missing, results)
    report = {"folder": str(folder), "present": present, "missing": missing, "films": results, "notes": str(notes)}
    (folder / "films.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
