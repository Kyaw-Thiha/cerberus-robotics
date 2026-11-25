#!/usr/bin/env python3
"""Item 3: what IS the arm PPO checkpoint? Print its structure and dims, and any saved config.

Pure torch: run inside the Isaac container (``isaaclab.sh -p``). Writes a JSON summary, never the weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    summary: dict = {"checkpoint": args.checkpoint, "top_type": type(ckpt).__name__}
    if isinstance(ckpt, dict):
        summary["top_keys"] = [str(k) for k in list(ckpt.keys())[:40]]
        for key in ("config", "cfg", "metadata", "obs_dim", "action_dim", "num_obs", "num_actions", "task"):
            if key in ckpt:
                value = ckpt[key]
                summary[key] = value if isinstance(value, (int, float, str, list, dict)) else str(type(value))
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("actor_state_dict")
        if isinstance(state, dict):
            shapes = {k: list(v.shape) for k, v in state.items() if hasattr(v, "shape")}
            summary["state_shapes_head"] = dict(list(shapes.items())[:12])
            summary["n_tensors"] = len(shapes)
            for k, shape in shapes.items():
                if len(shape) == 2 and ("actor" in k or "critic" in k) and "0" in k:
                    summary.setdefault("first_layer_shapes", {})[k] = shape
    text = json.dumps(summary, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
