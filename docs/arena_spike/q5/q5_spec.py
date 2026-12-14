#!/usr/bin/env python3
"""Build the q4_run spec JSON for the Q5 camera session (pure; no Isaac).

The base is the Q4 accepted configuration (``docs/arena_spike/q4/evidence/box_results/committed_config.json``):
pad boxes G2 (5 mm), drive 1000/100/50 and hold ``as_run``. The session adds only camera switches or one
place-phase knob per run; ``stills`` is forced off so no capture rig competes with the proof cameras.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
COMMITTED = REPO / "docs" / "arena_spike" / "q4" / "evidence" / "box_results" / "committed_config.json"
WORKING_KEYS = (
    "drive_stiffness",
    "drive_damping",
    "drive_effort",
    "asset",
    "pad_box_thickness_mm",
    "hold",
    "procedure",
)


def committed_config(path: str | Path = COMMITTED) -> dict:
    """The accepted Q4 physics/hold keys (an empty dict if the evidence file is absent)."""
    p = Path(path)
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text())
    spec = doc.get("spec") or {}
    return {k: spec[k] for k in WORKING_KEYS if k in spec}


def pick_spec(
    *,
    camera_mode: str | None = None,
    camera_resolution: int | None = None,
    camera_proof_dir: str | None = None,
    no_stills: bool = False,
    export_all: bool = False,
    place_hold_steps: int | None = None,
    descend_place_speed_scale: float | None = None,
    grasp_forward_offset_m: float | None = None,
    place_forward_offset_m: float | None = None,
    place_rot_tol: float | None = None,
    debug_closeup_camera: bool = False,
    debug_closeup_resolution: int | None = None,
    base: dict | None = None,
) -> dict:
    """One q4_run spec: the working pick config plus at most one experiment override."""
    spec = dict(committed_config() if base is None else base)
    spec.setdefault("procedure", "pick_pipeline")
    spec.setdefault("asset", "padboxes")
    spec.setdefault("pad_box_thickness_mm", 5.0)
    spec.setdefault("hold", "as_run")
    spec["stills"] = False  # no q4 stills rig: cameras are the configured sensors or off
    if camera_mode is not None:
        spec["enable_cameras"] = True
        spec["camera_mode"] = camera_mode
        spec["camera_resolution"] = int(camera_resolution or 224)
        if camera_proof_dir:
            spec["camera_proof_dir"] = camera_proof_dir
    if no_stills:
        spec["no_stills"] = True
    if export_all:
        spec["export_all"] = True
    if place_hold_steps is not None:
        spec["place_hold_steps"] = int(place_hold_steps)
    if descend_place_speed_scale is not None:
        spec["descend_place_speed_scale"] = float(descend_place_speed_scale)
    if grasp_forward_offset_m is not None:
        spec["grasp_forward_offset_m"] = float(grasp_forward_offset_m)
    if place_forward_offset_m is not None:
        spec["place_forward_offset_m"] = float(place_forward_offset_m)
    if place_rot_tol is not None:
        spec["place_rot_tol"] = float(place_rot_tol)
    if debug_closeup_camera:
        spec["debug_closeup_camera"] = True
        if debug_closeup_resolution is not None:
            spec["debug_closeup_resolution"] = int(debug_closeup_resolution)
    return spec


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Q5 q4_run spec builder")
    ap.add_argument("--camera-mode", choices=("fixed", "body", "none"), default=None)
    ap.add_argument("--camera-resolution", type=int, default=224)
    ap.add_argument("--camera-proof-dir", default=None)
    ap.add_argument("--no-stills", action="store_true")
    ap.add_argument("--export-all", action="store_true")
    ap.add_argument("--place-hold-steps", type=int, default=None)
    ap.add_argument("--descend-place-speed-scale", type=float, default=None)
    ap.add_argument("--grasp-forward-offset-m", type=float, default=None)
    ap.add_argument("--place-rot-tol", type=float, default=None)
    ap.add_argument("--place-forward-offset-m", type=float, default=None)
    ap.add_argument("--debug-closeup-camera", action="store_true")
    ap.add_argument("--debug-closeup-resolution", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = pick_spec(
        camera_mode=args.camera_mode,
        camera_resolution=args.camera_resolution,
        camera_proof_dir=args.camera_proof_dir,
        no_stills=args.no_stills,
        export_all=args.export_all,
        place_hold_steps=args.place_hold_steps,
        descend_place_speed_scale=args.descend_place_speed_scale,
        grasp_forward_offset_m=args.grasp_forward_offset_m,
        place_forward_offset_m=args.place_forward_offset_m,
        place_rot_tol=args.place_rot_tol,
        debug_closeup_camera=args.debug_closeup_camera,
        debug_closeup_resolution=args.debug_closeup_resolution,
    )
    print(json.dumps(spec, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
