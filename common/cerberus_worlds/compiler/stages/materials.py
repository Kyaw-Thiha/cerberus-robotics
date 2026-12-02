"""Stage ``materials``: turn the dataset's MDL materials into a layer the RTX renderer can texture.

The GRScenes scenes bind every material to an MDL shader that resolves only when ``MDL_SYSTEM_PATH`` points at the
dataset's ~800-file ``Materials`` folder, and pointing Kit at that folder crashes it at startup on our image (measured
2026-11-22). The working route, already in the repo, is ``scripts/scene_materials_to_preview.py``: build an equivalent
``UsdPreviewSurface`` material per MDL material, point the textures at the same files, and re-bind the visual geometry
in a NEW layer. This stage runs that script (it is pxr-only, no Kit, no GPU) and then does the thing the script does not:
it records what "real textures" means, measurably.

The check that matters (fail-fast with a measured reason, per the design rules): how many materials carry a diffuse
texture, and how many texture files are MISSING. A scene whose materials all resolve to a flat colour renders as a
placeholder and cannot be used for anything visual, so that number is a gate in ``validate``.

Products: ``render_layer.usd`` (a thin wrapper the package owns, referencing the generated metre-scale preview layer
beside the scene) and the script's JSON report in the manifest.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

NAME = "materials"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("fetch_check",)
#: Light scale the preview is built at. The render gate's exposure band is calibrated at this value (s14/s16, 0.30);
#: ``lighting`` may retune it on the GPU, but the layer is built once.
DEFAULT_LIGHT_SCALE = 0.30


def _run_preview(ctx, usd: Path, light_scale: float) -> dict[str, Any]:
    """Run the repo's materials preview on one scene layer; returns its JSON report."""
    script = Path(__file__).resolve().parents[4] / "scripts" / "scene_materials_to_preview.py"
    work = ctx.stage_work_dir("materials")
    report = work / f"{usd.stem}_materials.json"
    cmd = [sys.executable, str(script), "--usd", str(usd), "--out-dir", str(usd.parent),
           "--json", str(report), "--light-scale", f"{light_scale:.3f}"]
    ctx.guard.set_where(f"preview {usd.name}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False,
                          env={**os.environ, "CERBERUS_ON_POD": os.environ.get("CERBERUS_ON_POD", "0")})
    if report.is_file():
        data = json.loads(report.read_text(encoding="utf-8"))
        data["exit_code"] = proc.returncode
        if proc.returncode != 0:
            data["stderr_tail"] = proc.stderr[-1200:]
        return data
    raise RuntimeError(f"materials preview produced no report for {usd.name} (exit {proc.returncode}): "
                       f"{proc.stderr[-800:]}")



def author_collision_off_in_layer(stage: Any, root_path: str) -> int:
    """Author ``physics:collisionEnabled = false`` on every prim under ``root_path``; returns how many.

    Runs on the wrapper's own layer, so the opinions override the referenced preview without editing the dataset. Pure
    pxr, covered by a usd-core test. Rationale: PhysX cooks whatever has collision when the prim is created, so a
    post-spawn attribute write (``scene_env.author_collision_off``) only trims the tail of the cook.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return 0
    n = 0
    for prim in Usd.PrimRange(root):
        api = UsdPhysics.CollisionAPI.Apply(prim)
        attr = api.CreateCollisionEnabledAttr()
        if attr.Get() is not False:
            attr.Set(False)
            n += 1
    return n

def _count_materials(layer: Path) -> dict[str, Any]:
    """What the generated layer actually contains: materials, textured ones, unresolvable texture files.

    Walks the material prim's subtree for ``UsdShade.Shader`` prims and reads their inputs, rather than asking a material
    for its surface output: the surface-output API differs between USD builds (``GetShaderNodeOutput`` does not exist in
    usd-core 26.x -- measured on the house, where it turned a good layer into a failed stage), while the shader inputs are
    stable. A texture is any input whose value is a path ending in an image extension.
    """
    from pxr import Sdf, Usd, UsdShade

    stage = Usd.Stage.Open(str(layer), Usd.Stage.LoadNone)
    if stage is None:
        return {"opened": False}
    materials = 0
    textured = 0
    image_inputs: set[str] = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        materials += 1
        has_texture = False
        for node in Usd.PrimRange(prim):
            if not node.IsA(UsdShade.Shader):
                continue
            for attribute in node.GetAttributes():
                if not attribute.GetName().startswith("inputs:"):
                    continue
                value = attribute.Get()
                if isinstance(value, Sdf.AssetPath):
                    value = value.path
                if isinstance(value, str) and value.lower().rsplit(".", 1)[-1] in ("jpg", "jpeg", "png", "exr"):
                    image_inputs.add(value)
                    has_texture = True
        textured += int(has_texture)
    base = Path(str(layer)).parent
    missing = [p for p in sorted(image_inputs)
               if not (base / p).is_file() and not Path(p).is_absolute()]
    return {
        "opened": True,
        "materials": materials,
        "materials_with_texture": textured,
        "texture_paths": len(image_inputs),
        "texture_paths_missing": len(missing),
        "missing_sample": missing[:10],
    }


def run(ctx) -> dict[str, Any]:
    import os as _os

    from pxr import Usd, UsdGeom

    source = ctx.source
    if source.usd_path is None:
        raise RuntimeError("no scene USD (fetch_check reported the details)")
    # Door prims and articulated furniture live in the interaction layer; the visual layer to convert is that one when
    # it exists (it contains the navigation geometry too), else the navigation layer.
    usd = source.interaction_usd or source.usd_path
    light_scale = float(ctx.profile.section("exposure").get("light_scale", DEFAULT_LIGHT_SCALE))

    report = _run_preview(ctx, usd, light_scale)
    preview = usd.parent / "scene_preview_metric.usd"
    if not preview.is_file():
        raise RuntimeError(f"preview layer {preview.name} was not written (see the materials report)")
    counts = _count_materials(preview)

    # COLLISION OFF IN THE PREVIEW ITSELF. Round 7 measured why the wrapper is the wrong place: the spawner mounts the
    # reference under /World/render_scene/Preview and re-creates its prims, so override opinions authored on the wrapper's
    # /Scene do not travel with them (101 cook warnings, the warnings naming /World/render_scene/Preview/...). The preview
    # is a package-side generated file (not the dataset's), so editing it is safe and it is the layer whose prims exist.
    preview_disabled = 0
    try:
        from pxr import Sdf, Usd, UsdPhysics

        ps = Usd.Stage.Open(str(preview))
        if ps is not None:
            preview_disabled = author_collision_off_in_layer(ps, "/")
            ps.GetRootLayer().customLayerData = {
                **(ps.GetRootLayer().customLayerData or {}),
                "collision_disabled_prims": preview_disabled,
            }
            ps.GetRootLayer().Save()
            del ps
    except Exception as exc:  # a preview we cannot edit is a cook cost, not a failed compile
        ctx.log(f"materials: could not disable collisions in the preview: {exc}")

    # The package owns a thin wrapper so ``render_layer.usd`` is a package file. The wrapper references the generated
    # metre-scale preview beside the scene by RELATIVE path where possible, so the package keeps working when the data
    # root moves with it (the raw scene is never edited).
    out = ctx.path("render_layer.usd")
    tmp = out.with_name("render_layer.partial.usd")
    stage = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(root.GetPrim())
    try:
        ref = _os.path.relpath(preview, out.parent)
    except ValueError:  # different drives on some platforms
        ref = str(preview)
    stage.DefinePrim("/Scene/Preview").GetReferences().AddReference(ref)
    # COLLISION OFF ON THE VISUAL LAYER, authored INTO the wrapper. Measured session 17 (round 6): doing this after the
    # spawn in the loader cut PhysX cooking from 282 warnings to 79 but did not remove it, because the cook happens while
    # the prims are created - the attribute has to be there before the stage is populated. Authoring it as an override
    # opinion over the reference root keeps the raw dataset file untouched; the prims themselves arrive with the
    # reference, so the pass runs over the composed stage.
    collisions_disabled = author_collision_off_in_layer(stage, "/Scene")
    stage.GetRootLayer().customLayerData = {
        "compiler": "scene_compiler/materials",
        "source_preview": ref,
        "source_usd": str(usd),
        "light_scale": light_scale,
        "collision_disabled_prims": collisions_disabled,
    }
    stage.GetRootLayer().Save()
    del stage
    tmp.replace(out)

    # The scene's metres-per-unit is the raw layer's, so a reader of the wrapper must be told (the preview is metric).
    mpu = None
    raw = Usd.Stage.Open(str(usd))
    if raw is not None:
        mpu = float(UsdGeom.GetStageMetersPerUnit(raw))

    ctx.log(f"materials: {counts.get('materials', 0)} materials, {counts.get('materials_with_texture', 0)} textured, "
            f"{counts.get('texture_paths_missing', 0)} missing texture files")
    return {
        "preview_layer": str(preview),
        "preview_metric_meters_per_unit": 1.0,
        "source_layer": str(usd),
        "source_meters_per_unit": mpu,
        "render_layer": out.name,
        "light_scale": light_scale,
        "collision_disabled_prims": collisions_disabled,
        "counts": counts,
        # the preview script's own accounting (scripts/scene_materials_to_preview.py::build_layer)
        "preview_report": {
            "materials": report.get("materials"),
            "materials_with_diffuse_texture": report.get("materials_with_diffuse_texture"),
            "bindings": report.get("bindings"),
            "rebound": report.get("rebound"),
            "unbound": report.get("unbound"),
            "missing_texture_count": report.get("missing_texture_count"),
            "missing_textures": report.get("missing_textures"),
            "mdl_materials_deactivated": report.get("mdl_materials_deactivated"),
        },
        "preview_exit_code": report.get("exit_code"),
    }
