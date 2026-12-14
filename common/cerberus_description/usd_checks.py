"""CPU-only checks on a fused robot USD: does every actuated body actually have collision geometry, and where is
the TCP relative to the gripper pads?

Why this exists
---------------
The current default asset (`data/assets/go2_arx5/go2_arx5.usd`, built 2026-10-05) has collision prims **only on the
Go2 legs and trunk**: `link1..link8` and `eef_link` carry none, because the URDF's arm collision meshes point into
`third_party/arx-model` (gitignored, absent on the pod where the conversion ran) and `UrdfConverter` silently skipped
them. A gripper with no colliders cannot grip: it closes through the cube. The conversion script verified joints,
articulation roots and prim paths, but never asked this question, so the asset shipped broken and every run after
W2a failed at the grasp (Q2: 0/16, fingers 0.044 -> 0.023 -> 0.000 m with the cube unmoved).

Pure `pxr`; no Isaac, no GPU. Import lazily so importing this module is cheap and safe everywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

# Bodies that MUST have at least one collider for the arm to be able to touch anything. The Go2 bodies are checked
# too, but as a warning: a missing leg collider breaks locomotion rather than grasping, and the leg set is
# deliberately approximate (boxes/cylinders/spheres).
ARM_BODIES = ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8")
GRIPPER_PAD_BODIES = ("link7", "link8")
TCP_BODY = "eef_link"

# The TCP (a frame fixed to link6) must sit between the pads, not somewhere else entirely. The X5A fingers travel
# 0..0.044 m; a TCP more than this far from the pad centres means a grasp targets the wrong point.
TCP_TO_PAD_MID_MAX_M = 0.06
PAD_GAP_OPEN_M = 0.088
PAD_GAP_TOL_M = 0.02


@dataclass
class BodyReport:
    name: str
    path: str
    has_collision: bool
    collider_count: int = 0
    shape_types: list[str] = field(default_factory=list)
    mass_kg: float | None = None


def _colliders_under(prim, Usd, UsdPhysics) -> list:
    out = []
    for child in Usd.PrimRange(prim):
        if child != prim and child.HasAPI(UsdPhysics.CollisionAPI):
            out.append(child)
    return out


def bodies_and_colliders(stage) -> dict[str, BodyReport]:
    """Every rigid body in the stage with its collider count."""
    from pxr import Usd, UsdPhysics

    reports: dict[str, BodyReport] = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        colliders = _colliders_under(prim, Usd, UsdPhysics)
        mass = None
        if prim.HasAPI(UsdPhysics.MassAPI):
            value = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            mass = float(value) if value else None
        reports[prim.GetName()] = BodyReport(
            name=prim.GetName(),
            path=str(prim.GetPath()),
            has_collision=bool(colliders),
            collider_count=len(colliders),
            shape_types=sorted({c.GetTypeName() for c in colliders}),
            mass_kg=mass,
        )
    return reports


def _world_translation(stage, prim_path: str):
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return matrix.ExtractTranslation()


def grasp_geometry(stage, tcp: str = TCP_BODY, pads: tuple[str, str] = GRIPPER_PAD_BODIES) -> dict:
    """TCP position relative to the pad centres, in metres, at the stage's default pose.

    Pads are located by their first collider (the pad face) when one exists, else by the body prim itself. This is
    the number that decides whether a TCP-at-object-root grasp puts the pads on the object or above it.
    """
    from pxr import Usd, UsdPhysics

    report: dict = {"tcp": None, "pads": {}, "tcp_to_pad_mid_m": None, "tcp_minus_pad_mid_m": None,
                    "pad_gap_m": None, "notes": []}
    tcp_pos = None
    for prim in stage.Traverse():
        if prim.GetName() == tcp:
            tcp_pos = _world_translation(stage, str(prim.GetPath()))
            if tcp_pos is not None:
                break
    report["tcp"] = [round(float(v), 6) for v in tcp_pos] if tcp_pos is not None else None
    if tcp_pos is None:
        report["notes"].append(f"no prim named {tcp!r}")

    for pad in pads:
        pos = None
        for prim in stage.Traverse():
            if prim.GetName() != pad or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            colliders = _colliders_under(prim, Usd, UsdPhysics)
            if colliders:
                pos = _world_translation(stage, str(colliders[0].GetPath()))
                # a collider is often centred in its body frame; fall back to the body when the collider sits at 0
                if pos is not None and all(abs(float(v)) < 1e-9 for v in pos) and False:
                    pos = None
            if pos is None:
                pos = _world_translation(stage, str(prim.GetPath()))
            break
        if pos is not None:
            report["pads"][pad] = [round(float(v), 6) for v in pos]
    if tcp_pos is not None and len(report["pads"]) == 2:
        a, b = (report["pads"][p] for p in pads)
        mid = [(a[i] + b[i]) / 2.0 for i in range(3)]
        tcp_list = [float(tcp_pos[i]) for i in range(3)]
        report["tcp_to_pad_mid_m"] = round(math.dist(tcp_list, mid), 6)
        report["tcp_minus_pad_mid_m"] = [round(tcp_list[i] - mid[i], 6) for i in range(3)]
        report["pad_gap_m"] = round(math.dist([float(v) for v in a], [float(v) for v in b]), 6)
    return report


def verify_grasp_asset(
    path: str | Path, *, require: tuple[str, ...] = ARM_BODIES, pads: tuple[str, str] = GRIPPER_PAD_BODIES
) -> dict:
    """Open `path` and answer: can this gripper touch anything?

    Returns {"ok": bool, "failures": [...], "warnings": [...], "bodies": {...}, "grasp": {...}}.
    """
    from pxr import Usd

    path = Path(path)
    result: dict = {"path": str(path), "ok": False, "failures": [], "warnings": [], "bodies": {}, "grasp": {}}
    if not path.exists():
        result["failures"].append(f"asset not found: {path}")
        return result
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        result["failures"].append(f"cannot open {path}")
        return result

    bodies = bodies_and_colliders(stage)
    result["bodies"] = {name: vars(b) for name, b in bodies.items()}
    for name in require:
        body = bodies.get(name)
        if body is None:
            result["failures"].append(f"{name}: body missing from the stage")
        elif not body.has_collision:
            result["failures"].append(f"{name}: rigid body has no collider (the arm cannot touch anything)")
    for name, body in bodies.items():
        if name not in require and not body.has_collision:
            result["warnings"].append(f"{name}: no collider")

    result["grasp"] = grasp_geometry(stage, pads=pads)
    grasp = result["grasp"]
    if grasp["tcp_to_pad_mid_m"] is None:
        result["failures"].append("cannot measure the TCP against the pad centres (needs eef_link, link7, link8)")
    else:
        if grasp["tcp_to_pad_mid_m"] > TCP_TO_PAD_MID_MAX_M:
            result["failures"].append(
                f"TCP is {grasp['tcp_to_pad_mid_m']} m from the pad centres, above the {TCP_TO_PAD_MID_MAX_M} m limit"
            )
        if grasp["pad_gap_m"] is not None and abs(grasp["pad_gap_m"] - PAD_GAP_OPEN_M) > PAD_GAP_TOL_M:
            result["warnings"].append(
                f"pad gap at the default pose is {grasp['pad_gap_m']} m, expected about {PAD_GAP_OPEN_M} m"
            )
    result["ok"] = not result["failures"]
    return result
