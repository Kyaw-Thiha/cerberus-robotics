"""CLI for the articulation audit.

Primary invocation (task contract)::

    python -m common.cerberus_worlds.compiler.articulation_audit.cli --usd <path> --out <json>

Other modes:
  * ``--usd`` repeatable + ``--out-dir DIR`` for batch audits (one JSON per input; no scene data in git);
  * ``--overlay-out <json>`` writes the OVERLAY PLAN for missing mass/damping (source USD never modified);
  * ``--audits <json>... --render-md docs/articulation_audit.md [--summary-out json]`` renders Markdown tables;
  * ``--audits <json> --gpu-results <dir-or-json> --out merged.json`` folds Box A results into the audit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .assign_missing_physics import plan_overlay, write_overlay_plan
from .gpu_stage import merge_gpu_results
from .opening_direction import opening_direction_counts
from .schema import AuditDocument, validate_document
from .table import render_markdown, write_summary
from .usd_inspect import inspect_usd, load_config


def write_document(doc: AuditDocument, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = doc.to_dict()
    errors = validate_document(data)
    if errors:
        raise ValueError("audit document failed schema validation: " + "; ".join(errors))
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _safe_name(usd_path: str, index: int) -> str:
    parts = [p for p in Path(usd_path).parts if p not in ("/", "\\")][-4:]
    name = "__".join(parts) or f"item_{index}"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    if not name.endswith(".json"):
        name += ".json"
    return f"{index:04d}_{name}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="articulation-audit",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--usd", action="append", default=[], help="USD path (model instance or interaction scene)")
    p.add_argument("--out", default=None, help="output JSON for a single audit/merge")
    p.add_argument("--out-dir", default=None, help="batch output directory (one JSON per --usd)")
    p.add_argument("--set-label", default=None, help="object_set label stored in the document")
    p.add_argument("--kind", default=None, help="kind hint for a standalone synthetic model USD")
    p.add_argument("--config", default=None, help="override config.yaml")
    p.add_argument("--overlay-out", default=None, help="write OVERLAY PLAN JSON for missing mass/damping")
    p.add_argument("--audits", action="append", default=[], help="existing audit JSONs (render/merge mode)")
    p.add_argument("--gpu-results", default=None, help="GPU result directory/file to merge into candidates")
    p.add_argument("--render-md", default=None, help="write Markdown tables here")
    p.add_argument("--summary-out", default=None, help="write sanitized summary JSON here")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.usd and not args.audits:
        parser.error("one of --usd or --audits is required")
    cfg = load_config(args.config)
    docs: list[AuditDocument] = []
    if args.usd:
        for index, usd in enumerate(args.usd):
            doc = inspect_usd(usd, cfg=cfg, object_set=args.set_label, kind_hint=args.kind)
            if args.gpu_results:
                doc = merge_gpu_results(doc, args.gpu_results, cfg)
            docs.append(doc)
            if args.out_dir:
                Path(args.out_dir).mkdir(parents=True, exist_ok=True)
                write_document(doc, Path(args.out_dir) / _safe_name(usd, index))
            if args.overlay_out and len(args.usd) == 1:
                write_overlay_plan(plan_overlay(doc, cfg), args.overlay_out)
        if len(args.usd) == 1 and args.out:
            write_document(docs[0], args.out)
    if args.audits:
        for index, path in enumerate(args.audits):
            data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
            doc = AuditDocument.from_dict(data)
            if args.gpu_results:
                doc = merge_gpu_results(doc, args.gpu_results, cfg)
            docs.append(doc)
            if args.out_dir:
                Path(args.out_dir).mkdir(parents=True, exist_ok=True)
                write_document(doc, Path(args.out_dir) / f"{index:04d}_{Path(path).name}")
        if args.out and len(docs) == 1:
            write_document(docs[0], args.out)
    if args.render_md:
        render_markdown(docs, args.render_md)
    if args.summary_out:
        write_summary(docs, args.summary_out)
    if args.render_md or args.summary_out:
        counts = opening_direction_counts(docs)
        print(
            "openable joints opening toward lower limit: "
            f"{counts['openable_joints_opening_to_lower']} "
            f"(upper {counts['upper']}, unknown {counts['unknown']}, "
            f"openable {counts['openable_joints']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
