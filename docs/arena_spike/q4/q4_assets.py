"""Q4 pad-box assets: build the 10 mm variant and record/compare what was built.

The 5 mm diagnostic asset already exists (``data/assets/go2_arx5/go2_arx5_padboxes.usd``); G2/G7's "10 mm or more
thick boxes" needs a second file. This module drives the EXISTING builder
(``docs/arena_spike/q3/make_pad_box_asset.py``) with an explicit thickness; it does not reimplement the geometry.

Measured fact worth knowing before trusting any md5: the builder is NOT byte-reproducible. Three builds from the
same patched USD and URDF produced three different md5s while their geometry reports were identical, because the
USD crate export numbers the flattened prototypes in a different order. So the reproduction gate here is semantic
(collider set, box size/pose, deactivated prims), and a file's md5 only identifies the bytes that ran.

    python docs/arena_spike/q4/q4_assets.py --thickness-mm 10 --out data/assets/go2_arx5/go2_arx5_padboxes10.usd
    python docs/arena_spike/q4/q4_assets.py --compare data/assets/go2_arx5/go2_arx5_padboxes.usd
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_Q3 = _REPO / "docs" / "arena_spike" / "q3"
for _path in (str(_REPO), str(_Q3)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

ASSETS = _REPO / "data" / "assets" / "go2_arx5"
PATCHED = ASSETS / "go2_arx5_patched.usd"
URDF = ASSETS / "go2_arx5.urdf" if (ASSETS / "go2_arx5.urdf").exists() else ASSETS / "urdf" / "go2_arx5.urdf"
PADBOXES_5MM = ASSETS / "go2_arx5_padboxes.usd"
PADBOXES_10MM = ASSETS / "go2_arx5_padboxes10.usd"
ARTIFACT_10MM = _REPO / "docs" / "arena_spike" / "q4" / "q4_artifact_padboxes10.json"
ARTIFACT_5MM = _REPO / "docs" / "arena_spike" / "q3" / "artifact_padboxes.json"


def build(thickness_mm: float, out_path: Path | str | None = None, json_path: Path | str | None = None,
          split_scale: bool = False) -> dict:
    """Build a pad-box asset of the requested thickness with the Q3 builder. Returns its report."""
    import make_pad_box_asset

    out_path = Path(out_path) if out_path is not None else (PADBOXES_5MM if thickness_mm == 5 else PADBOXES_10MM)
    report = make_pad_box_asset.make_padboxes(PATCHED, URDF, out_path, thickness_m=float(thickness_mm) / 1000.0,
                                              split_translate_scale=split_scale)
    if json_path is not None:
        Path(json_path).write_text(json.dumps(report, indent=2))
    return report


def audit(path: Path | str, cube_width: float = 0.048) -> dict:
    """Run the Q3 static asset audit on a built file (rows: PASS / FAIL / UNKNOWN)."""
    import audit_asset

    return audit_asset.audit(str(path), cube_width)


def record(path: Path | str) -> dict:
    """Identity of the bytes: absolute path, byte size, md5. md5 identifies a build, it does not reproduce it."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "exists": False}
    raw = path.read_bytes()
    return {"path": str(path), "exists": True, "size_bytes": len(raw), "md5": hashlib.md5(raw).hexdigest()}


def finger_state(path: Path | str) -> dict:
    """The semantics that must reproduce: per finger, the active colliders, box size/pose, and inactive hull paths."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise SystemExit(f"cannot open {path}")
    out: dict = {"link7": {"colliders": [], "inactive_known": []},
                 "link8": {"colliders": [], "inactive_known": []}}
    for link in out:
        body = next((p for p in stage.Traverse() if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        if body is None:
            continue
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if prim == body or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            scale = prim.GetAttribute("xformOp:scale")
            translate = prim.GetAttribute("xformOp:translate")
            own_translate = translate.Get() if translate else None
            parent_translate = None
            if own_translate is None:
                parent = prim.GetParent()
                attr = parent.GetAttribute("xformOp:translate") if parent and parent.IsValid() else None
                parent_translate = attr.Get() if attr else None
            out[link]["colliders"].append({
                "path": str(prim.GetPath()).replace(str(body.GetPath()), f"<{link}>"),
                "type": str(prim.GetTypeName()),
                "scale": [round(float(v), 9) for v in scale.Get()] if scale and scale.Get() else None,
                "translate": [round(float(v), 9) for v in own_translate] if own_translate is not None else None,
                "parent_translate": [round(float(v), 9) for v in parent_translate]
                if parent_translate is not None else None,
                "active": bool(prim.IsActive()),
            })
        for candidate in (f"{body.GetPath()}/{link}_1", f"{body.GetPath()}/colliders/{link}_collision"):
            prim = stage.GetPrimAtPath(candidate)
            if prim and prim.IsValid():
                out[link]["inactive_known"].append({
                    "path": str(candidate).replace(str(body.GetPath()), f"<{link}>"),
                    "active": bool(prim.IsActive()),
                })
        out[link]["colliders"].sort(key=lambda item: item["path"])
        out[link]["inactive_known"].sort(key=lambda item: item["path"])
    out["deactivated"] = _deactivated_paths(path)
    return out


def _deactivated_paths(path: Path | str) -> list[dict]:
    """State of the four known hull collider prims per finger.

    The crate export drops inactive prims, so a successful deactivation usually shows up as ``present: false``
    (MEASURED on both pad-box files). An *active* hull would show up here and, more importantly, in the collider
    census the gate checks.
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    found = []
    for link in ("link7", "link8"):
        body = next((p for p in stage.Traverse() if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        if body is None:
            continue
        for suffix in (f"{link}_1", f"colliders/{link}_collision"):
            prim = stage.GetPrimAtPath(f"{body.GetPath()}/{suffix}")
            present = bool(prim and prim.IsValid())
            found.append({"path": f"{link}/{suffix}", "present": present,
                          "active": bool(prim.IsActive()) if present else None})
    return sorted(found, key=lambda item: item["path"])


def compare(a: Path | str, b: Path | str) -> dict:
    """Semantic comparison of two built assets (md5 alone proves nothing: see the module docstring)."""
    sa, sb = finger_state(a), finger_state(b)
    same = sa == sb
    return {"same": same, "a": str(a), "b": str(b), "state_a": sa, "state_b": sb}


def asset_table(paths=None) -> dict:
    paths = paths or [ASSETS / "go2_arx5.usd", PATCHED, PADBOXES_5MM, PADBOXES_10MM]
    return {Path(p).name: record(p) for p in paths}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thickness-mm", type=float, default=None, help="build a pad-box asset of this thickness")
    ap.add_argument("--out", default="")
    ap.add_argument("--split-scale", action="store_true",
                    help="parent xform translate + child Cube scale (Isaac Sim 6 guidance)")
    ap.add_argument("--json", default="")
    ap.add_argument("--audit", default="", help="path to audit")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None)
    ap.add_argument("--state", default="", help="print the semantic finger state of a built asset")
    args = ap.parse_args(argv)
    if args.thickness_mm is not None:
        out = Path(args.out) if args.out else (PADBOXES_10MM if args.thickness_mm == 10 else PADBOXES_5MM)
        report = build(args.thickness_mm, out, args.json or None, split_scale=args.split_scale)
        print(f"built {out}: size={[p['size_m'] for p in report['pads'].values()]} "
              f"deactivated={len(report['deactivated'])}")
        print(json.dumps(record(out)))
    if args.audit:
        result = audit(args.audit)
        print(json.dumps(result["counts"]))
    if args.compare:
        result = compare(args.compare[0], args.compare[1])
        print(f"same_semantics={result['same']}")
    if args.state:
        print(json.dumps(finger_state(args.state), indent=2))
    if not any((args.thickness_mm is not None, args.audit, args.compare, args.state)):
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
