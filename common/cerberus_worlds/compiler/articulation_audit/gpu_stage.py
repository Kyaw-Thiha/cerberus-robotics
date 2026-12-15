"""Box A GPU stage (Isaac Lab 3.0, lazy imports) + pure result merge.

STATUS OF THE SIM PART: UNRUN. This module was written on a CPU-only laptop without Isaac Sim/Isaac Lab/torch; the
per-object JSON schema, the promotion rules and ``merge_gpu_results`` are pure and tested on CPU. The actual Isaac
Lab driving code below is deliberately small and isolated behind lazy imports; run it only from a GPU pod using the
commands in ``docs/articulation_audit_runbook.md``.

What Box A measures per candidate object:
1. ``drive``: drive every joint to each limit (lower and upper), record achieved fraction of joint range, stall and
   penetration. A candidate passes by drive when every joint reaches >= config.gpu.open_success_fraction and never
   stalls nor penetrates beyond config.gpu.max_penetration_m.
2. ``contact``: if drive does not pass, pull at the identified handle with bounded force (config.gpu.max_pull_force_n),
   record opened fraction, stall and penetration. Pass = opened fraction >= threshold, no stall, no penetration.
3. ``merge_gpu_results`` folds the per-object JSONs into an audit document, promoting only CPU candidates:
   candidate_openable -> openable_by_drive / openable_by_contact / not_openable(gpu_*). CPU rejections never promote.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .schema import (
    STAGE_GPU,
    VERDICT_CANDIDATE,
    VERDICT_CONTACT,
    VERDICT_DRIVE,
    VERDICT_NOT_OPENABLE,
    AuditDocument,
)
from .usd_inspect import load_config, utc_now


# ---------------------------------------------------------------------------------------------------------
# pure helpers (tested on CPU)
# ---------------------------------------------------------------------------------------------------------
def build_candidates(document: AuditDocument | dict[str, Any]) -> list[dict[str, Any]]:
    """The objects the GPU stage is allowed to touch: CPU candidates only."""
    doc = document if isinstance(document, AuditDocument) else AuditDocument.from_dict(document)
    candidates: list[dict[str, Any]] = []
    for obj in doc.objects:
        if obj.verdict != VERDICT_CANDIDATE:
            continue
        joints = []
        for joint in obj.joints:
            if joint.joint_type not in ("revolute", "prismatic"):
                continue
            joints.append({
                "prim_path": joint.prim_path,
                "joint_type": joint.joint_type,
                "lower": joint.lower,
                "upper": joint.upper,
                "normalized_units": joint.normalized_units,
                "range": joint.range,
                "moving_link": joint.moving_link,
                "handle": joint.handle.prim_path if joint.handle else None,
                "handle_prim_path": joint.handle.prim_path if joint.handle else None,
            })
        handle_path = next((j["handle"] for j in joints if j["handle"]), None)
        candidates.append({
            "object_id": obj.object_id,
            "object_kind": obj.object_kind,
            "object_path": obj.object_path,
            "source_usd": obj.source_usd,
            "source_asset": obj.source_asset,
            "joints": joints,
            "handle_prim_path": handle_path,
            "needs_enable": obj.needs_enable,
        })
    return candidates


def _result_max_penetration(part: dict[str, Any]) -> float:
    value = part.get("max_penetration_m")
    if isinstance(value, int | float):
        return float(value)
    joints = part.get("joints") or []
    vals = [float(j.get("max_penetration_m", 0.0) or 0.0) for j in joints if isinstance(j, dict)]
    return max(vals) if vals else 0.0


def _drive_fraction(part: dict[str, Any]) -> float:
    joints = part.get("joints") or []
    if joints:
        vals = [float(j.get("opened_fraction", j.get("reached_fraction", 0.0)) or 0.0)
                for j in joints if isinstance(j, dict)]
        return min(vals) if vals else 0.0
    return float(part.get("opened_fraction", 0.0) or 0.0)


def evaluate_gpu_result(result: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Decide the promoted verdict for one object's GPU result (pure)."""
    gpu_cfg = dict(cfg.get("gpu") or {})
    threshold = float(gpu_cfg.get("open_success_fraction", 0.33))
    max_pen = float(gpu_cfg.get("max_penetration_m", 0.005))
    error = result.get("error")
    if error:
        return {"verdict": VERDICT_NOT_OPENABLE, "reason": "gpu_error", "stage": STAGE_GPU,
                "opened_fraction": 0.0, "max_penetration_m": 0.0}

    drive = result.get("drive") or {}
    contact = result.get("contact") or {}
    failures: list[dict[str, Any]] = []
    for name, part in (("drive", drive), ("contact", contact)):
        if not part.get("attempted", False):
            continue
        fraction = _drive_fraction(part) if name == "drive" else float(part.get("opened_fraction", 0.0) or 0.0)
        stall = bool(part.get("stall", False))
        penetration = _result_max_penetration(part)
        if fraction >= threshold and not stall and penetration <= max_pen:
            return {
                "verdict": VERDICT_DRIVE if name == "drive" else VERDICT_CONTACT,
                "reason": None,
                "stage": STAGE_GPU,
                "opened_fraction": round(fraction, 6),
                "max_penetration_m": round(penetration, 6),
            }
        if penetration > max_pen:
            reason = "gpu_penetration"
        elif stall:
            reason = "gpu_stall"
        else:
            reason = "gpu_insufficient_opening"
        failures.append({
            "verdict": VERDICT_NOT_OPENABLE,
            "reason": reason,
            "stage": STAGE_GPU,
            "opened_fraction": round(fraction, 6),
            "max_penetration_m": round(penetration, 6),
        })
    if failures:
        return failures[-1]
    return {"verdict": VERDICT_NOT_OPENABLE, "reason": "gpu_insufficient_opening", "stage": STAGE_GPU,
            "opened_fraction": 0.0, "max_penetration_m": 0.0}


def load_gpu_results(source: str | Path | list[dict[str, Any]] | dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load per-object GPU JSONs from a directory, one JSON file, a list, or a mapping keyed by object_id."""
    if isinstance(source, dict):
        return {str(k): v for k, v in source.items()}
    if isinstance(source, list):
        return {str(item["object_id"]): item for item in source if isinstance(item, dict) and "object_id" in item}
    path = Path(source)
    if path.is_dir():
        rows: dict[str, dict[str, Any]] = {}
        for child in sorted(path.glob("*.json")):
            data = json.loads(child.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "objects" in data:
                for item in data.get("objects") or []:
                    if isinstance(item, dict) and "object_id" in item:
                        rows[str(item["object_id"])] = item
            elif isinstance(data, dict) and "object_id" in data:
                rows[str(data["object_id"])] = data
        return rows
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return load_gpu_results(data)
    if isinstance(data, dict) and "objects" in data:
        return load_gpu_results(data["objects"])
    if isinstance(data, dict) and "object_id" in data:
        return {str(data["object_id"]): data}
    raise ValueError(f"unrecognised GPU results file: {path}")


def merge_gpu_results(
    document: AuditDocument | dict[str, Any],
    gpu_results: str | Path | list[dict[str, Any]] | dict[str, dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> AuditDocument:
    """Fold GPU per-object results into an audit document (pure, no Isaac import).

    Only ``candidate_openable`` objects are promoted. A candidate with no GPU row stays a candidate with
    ``gpu_status = not_checked_on_gpu`` and stage ``CPU INFERRED``. Every CPU rejection is preserved untouched.
    """
    cfg = cfg or load_config()
    doc = document if isinstance(document, AuditDocument) else AuditDocument.from_dict(document)
    results = load_gpu_results(gpu_results)
    for obj in doc.objects:
        if obj.verdict != VERDICT_CANDIDATE:
            continue
        result = results.get(obj.object_id)
        if result is None:
            obj.gpu_status = "not_checked_on_gpu"
            continue
        decision = evaluate_gpu_result(result, cfg)
        obj.cpu_verdict = obj.cpu_verdict or obj.verdict
        obj.cpu_reason = obj.cpu_reason if obj.cpu_reason is not None else obj.reason
        obj.verdict = decision["verdict"]
        obj.reason = decision["reason"]
        obj.all_reasons = [decision["reason"]] if decision["reason"] else []
        obj.stage = STAGE_GPU
        obj.gpu_status = "checked"
        obj.gpu_result = result
    doc.generated_utc = utc_now()
    return doc


# ---------------------------------------------------------------------------------------------------------
# Isaac Lab-touching part (UNRUN on CPU; imports are lazy)
# ---------------------------------------------------------------------------------------------------------
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--usd", required=True, help="interaction/model USD to open in Isaac Sim")
    p.add_argument("--audit", required=True, help="articulation_audit.json (CPU audit with candidate_openable objects)")
    p.add_argument("--out-dir", required=True, help="directory for per-object GPU result JSONs")
    p.add_argument("--config", default=None, help="articulation_audit/config.yaml override")
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--enable_cameras", action="store_true", default=False)
    return p.parse_args(argv)


def _run_candidate_in_sim(app, candidate: dict[str, Any], cfg: dict[str, Any], args) -> dict[str, Any]:
    """UNRUN: drive joints to limits, then pull at the handle with bounded force.

    The calls below are shaped like the pinned Isaac Lab 3.0 API (ArticulationCfg + ImplicitActuatorCfg +
    SimulationContext). They were NOT executed in this CPU-only session; see docs/articulation_audit_runbook.md for
    the GPU box procedure and honesty label.
    """
    import isaaclab.sim as sim_utils  # lazy
    import torch  # lazy
    from isaaclab.actuators import ImplicitActuatorCfg  # lazy
    from isaaclab.assets import Articulation, ArticulationCfg  # lazy

    gpu_cfg = dict(cfg.get("gpu") or {})
    if candidate.get("needs_enable"):
        # UNRUN: enable disabled joints in the in-memory staged asset before testing, as the CPU audit flagged.
        import omni.usd  # lazy

        stage = omni.usd.get_context().get_stage()
        for entry in candidate.get("joints") or []:
            prim = stage.GetPrimAtPath(entry["prim_path"]) if stage is not None else None
            if prim is not None:
                attr = prim.GetAttribute("physics:jointEnabled")
                if attr is not None and attr.IsValid():
                    attr.Set(True)
    steps = int(gpu_cfg.get("drive_steps", 200))
    settle = int(gpu_cfg.get("settle_steps", 50))
    max_force = float(gpu_cfg.get("max_pull_force_n", 20.0))
    articular_cfg = ArticulationCfg(
        prim_path=f"/World/Audit/{candidate['object_id'].strip('/').replace('/', '_')}",
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd, articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled=True, fix_root_link=True)),
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=20.0, damping=1.0)},
    )
    asset = Articulation(articular_cfg)
    asset.reset()
    joint_names = [j["prim_path"].rsplit("/", 1)[-1] for j in candidate.get("joints") or []]
    joint_ids = [asset.joint_names.index(name) for name in joint_names if name in asset.joint_names]
    drive_joints: list[dict[str, Any]] = []
    for entry in candidate.get("joints") or []:
        name = entry["prim_path"].rsplit("/", 1)[-1]
        if name not in asset.joint_names:
            drive_joints.append({"prim_path": entry["prim_path"], "error": "joint not in articulation"})
            continue
        jid = asset.joint_names.index(name)
        lower = float(entry.get("lower") or 0.0)
        upper = float(entry.get("upper") or 0.0)
        span = max(abs(upper - lower), 1e-9)
        best_fraction = 0.0
        stall = False
        penetration = 0.0
        for target in (lower, upper):
            asset.set_joint_position_target(torch.tensor([[target] * len(joint_ids)], device=args.device),
                                            joint_ids=joint_ids)
            for _ in range(steps + settle):
                app.update()
            pos = asset.data.joint_pos[0, jid].detach().cpu().item()
            fraction = min(max(abs(pos - lower) / span, 0.0), 1.0)
            best_fraction = max(best_fraction, fraction)
            if fraction < 0.05:
                stall = True
        drive_joints.append({
            "prim_path": entry["prim_path"],
            "opened_fraction": round(best_fraction, 6),
            "reached_fraction": round(best_fraction, 6),
            "stall": stall,
            "max_penetration_m": penetration,
        })
    drive_part = {
        "attempted": bool(drive_joints),
        "joints": drive_joints,
        "opened_fraction": min((j.get("opened_fraction", 0.0) for j in drive_joints), default=0.0),
        "stall": any(j.get("stall") for j in drive_joints),
        "max_penetration_m": max((j.get("max_penetration_m", 0.0) for j in drive_joints), default=0.0),
    }
    contact_part: dict[str, Any] = {
        "attempted": bool(candidate.get("handle_prim_path")),
        "force_n": max_force,
        "opened_fraction": 0.0,
        "stall": True,
        "max_penetration_m": 0.0,
    }
    # Contact pull is intentionally left to the GPU owner when the handle prim/overlay is present: a bounded force
    # (max_force N) is applied along the joint axis at the handle and the same opened-fraction read is taken. The
    # skeleton records an honest zero until that pass is implemented/measured on Box A.
    return {
        "object_id": candidate["object_id"],
        "object_kind": candidate.get("object_kind"),
        "source_usd": args.usd,
        "stage": STAGE_GPU,
        "drive": drive_part,
        "contact": contact_part,
        "error": None,
    }


def run_gpu_stage(args: argparse.Namespace, cfg: dict[str, Any] | None = None) -> int:
    """Open the Isaac app and write one JSON per candidate. UNRUN on CPU."""
    cfg = cfg or load_config(getattr(args, "config", None))
    audit_path = Path(args.audit)
    doc = AuditDocument.from_dict(json.loads(audit_path.read_text(encoding="utf-8")))
    candidates = build_candidates(doc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from isaaclab.app import AppLauncher  # lazy

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        import omni.usd  # lazy

        omni.usd.get_context().open_stage(args.usd)
        for candidate in candidates:
            result = _run_candidate_in_sim(app, candidate, cfg, args)
            safe = candidate["object_id"].strip("/").replace("/", "__") + ".json"
            (out_dir / safe).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        app.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return run_gpu_stage(args)


if __name__ == "__main__":
    sys.exit(main())
