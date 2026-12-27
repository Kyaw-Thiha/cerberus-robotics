"""S26 box check: 0 and 0.6 kg, estimator off and on, saving hand paths and weight estimates.

Runs weight_delay_test.py unchanged; --est filter=..,rate=..,open_zero=1 changes the estimator.
"""
import dataclasses, importlib.util, os, sys
from pathlib import Path
import numpy as np

root = Path("/workspace/cerberus"); sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("wdt", root / "policy/locomotion/eval/weight_delay_test.py")
w = importlib.util.module_from_spec(spec); sys.modules["wdt"] = w; spec.loader.exec_module(w)
opt = {}
if "--est" in sys.argv:
    i = sys.argv.index("--est"); opt = dict(x.split("=") for x in sys.argv[i + 1].split(",")); del sys.argv[i:i + 2]
out = Path(sys.argv[sys.argv.index("--out-dir") + 1]); out.mkdir(parents=True, exist_ok=True)
cells0, batch0, metric0, new0 = w.weight_cells, w.run_weight_batch, w.weight_response_metrics, w._new_estimator
w.weight_cells = lambda cfg, args: [c for c in cells0(cfg, args) if c["weight_kg"] in (0.0, 0.6) and (c["estimator"] == "on" or not opt)]
paths, kg = [], []

def new_estimator(enabled):
    est = new0(enabled)
    est.config = dataclasses.replace(est.config, filter_time_s=float(opt.get("filter", est.config.filter_time_s)),
                                     max_rate_kg_s=float(opt.get("rate", est.config.max_rate_kg_s)))
    inner = est.update_values
    def update_values(**k):
        r = inner(**k)
        if "open_zero" in opt:  # nothing can hang from an open gripper: forget the weight at once
            opened = k["finger_q"].max(dim=-1).values >= est.config.gripper_open_above_m
            est._kg = est._kg.masked_fill(opened.to(est._kg.device), 0.0); r = (est._kg, r[1])
        kg.append(r[0].detach().cpu().numpy().copy()); return r
    est.update_values = update_values
    return est

def metrics(actual, *a, **k):
    paths.append((np.asarray(actual).copy(), k.get("fall_step"))); return metric0(actual, *a, **k)

def batch(env, body, card, cells, cfg, **k):
    paths.clear(); kg.clear(); rows = batch0(env, body, card, cells, cfg, **k)
    est = np.array(kg) if kg else None; at = 0
    for row, (p, fall) in zip(rows, paths):
        n = p.shape[1]
        np.savez_compressed(out / f"{k['body_name']}__{row['name']}.npz", hand=p, fall_step=fall,
                            est_kg=est[:, at:at + n] if est is not None else np.zeros(0), load=row["load_step"], release=row["release_step"])
        at += n
    return rows

w._new_estimator, w.weight_response_metrics, w.run_weight_batch = new_estimator, metrics, batch
raise SystemExit(w.main())
