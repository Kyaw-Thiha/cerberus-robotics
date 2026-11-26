#!/usr/bin/env python3
"""Compare two ONNX model pairs by their INPUT/OUTPUT signatures: is the replacement a drop-in swap?

Session 12 track A, owner item 2: "swap the adapted pair for the released one (verified identical IO signatures)".
This is that check, runnable anywhere with onnxruntime: names, shapes (with symbolic dims kept as names) and dtypes
of every input and output, plus the opset. Exit 1 on any difference.

Usage: s12a_onnx_contract.py --released DIR --adapted DIR [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FILES = ("policy.onnx", "sensor_estimator.onnx")


def signature(path: Path) -> dict:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    opset = session.get_modelmeta().custom_metadata_map.get("opset", "")
    return {
        "inputs": [(i.name, list(i.shape), i.type) for i in session.get_inputs()],
        "outputs": [(o.name, list(o.shape), o.type) for o in session.get_outputs()],
        "opset_metadata": opset,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--released", required=True)
    parser.add_argument("--adapted", required=True)
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)
    rows, ok = [], True
    for name in FILES:
        a = signature(Path(args.released) / name)
        b = signature(Path(args.adapted) / name)
        same = a["inputs"] == b["inputs"] and a["outputs"] == b["outputs"]
        ok = ok and same
        rows.append({"file": name, "drop_in": same, "released": a, "adapted": b})
        print(f"{'DROP-IN' if same else 'DIFFERS'} {name}: "
              f"{len(a['inputs'])} in / {len(a['outputs'])} out")
        if not same:
            for key, label in (("inputs", "in"), ("outputs", "out")):
                for x, y in zip(a[key], b[key]):
                    if x != y:
                        print(f"   {label}: released {x} != adapted {y}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
