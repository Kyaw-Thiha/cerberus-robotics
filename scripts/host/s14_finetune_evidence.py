#!/usr/bin/env python3
"""Session 14 item 7 step 1: the fine-tune's evidence, from the records that were kept.

The owner asked: is the fine-tune converged, and what are its metrics? The training logs (TensorBoard event files)
from the resumed run were NOT kept -- the run's ``log_dir`` died with the training VM and only the checkpoints, the
evaluation records and the reports were copied out. So this script plots what DOES exist and says plainly what is
missing instead of inventing a learning curve:

* the three checkpoints that were evaluated (released = model_15000, adapted@15750, adapted@16199) x arm off / on;
* for each: falls per env-second, mean and p95 velocity-tracking error, achieved speed, the >8 Hz front/rear band and
  the attitude-rate p99 -- the same fields the session-12 report quotes;
* a plateau reading: a difference is called real only when it is larger than the seed noise the sampling implies
  (64 envs x 20 s, deaths ~ Poisson, so a fall-count sd of ~sqrt(N)).

    python3 scripts/host/s14_finetune_evidence.py --dir outputs/scratch/s12/b/jeplo \
        --out outputs/videos/2026-11-27_s14/finetune_evidence.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

FILES = {
    ("released (model_15000)", "arm off"): "mass_0.json",
    ("released (model_15000)", "arm on"): "mass_1.624.json",
    ("adapted @15750", "arm off"): "adapted15750_0.json",
    ("adapted @15750", "arm on"): "adapted15750_1.624.json",
    ("adapted @16199", "arm off"): "adapted16200_0.json",
    ("adapted @16199", "arm on"): "adapted16200_1.624.json",
}

ORDER = ["released (model_15000)", "adapted @15750", "adapted @16199"]


def load(directory: Path) -> dict:
    rows = {}
    for (checkpoint, arm), name in FILES.items():
        path = directory / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        falls = data.get("falls", {})
        tracking = data.get("tracking", {})
        band = data.get("band_energy", {})
        rows.setdefault(checkpoint, {})[arm] = {
            "falls": falls.get("death_events"),
            "env_seconds": falls.get("env_seconds"),
            "death_rate_per_env_s": falls.get("death_rate_per_env_s"),
            "mean_err_mps": tracking.get("mean_abs_err_mps"),
            "p95_err_mps": tracking.get("p95_abs_err_mps"),
            "mean_actual_mps": tracking.get("mean_actual_mps"),
            "front_over_rear": band.get("front_over_rear"),
            "attitude_p99_radps": data.get("attitude_rate_p99_radps"),
            "envs": data.get("num_envs"),
            "steps": data.get("steps"),
            "source": name,
        }
    return rows


def noise_note(rows: dict) -> str:
    counts = [v["falls"] for cell in rows.values() for v in cell.values() if v.get("falls") is not None]
    if not counts:
        return "no fall counts in the records"
    mean = sum(counts) / len(counts)
    sd = math.sqrt(max(mean, 1.0))
    return (f"fall counts are ~Poisson over {len(counts)} cells with a mean of {mean:.0f}, so a difference of fewer "
            f"than about {sd:.0f} deaths is one cloud, not an ordering; 64 envs x 20 s per cell, one seed.")


def plot(rows: dict, out: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - the table is the deliverable; the plot is a convenience
        return None
    labels = [c for c in ORDER if c in rows]
    if not labels:
        return None
    x = list(range(len(labels)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    metrics = (
        ("p95_err_mps", "p95 velocity error (m/s)", "arm on"),
        ("death_rate_per_env_s", "falls per env-second", "arm on"),
        ("front_over_rear", ">8 Hz front/rear band", "arm on"),
    )
    for ax, (key, title, arm) in zip(axes, metrics, strict=False):
        for name, style in (("arm off", "o--"), ("arm on", "o-")):
            ys = [rows[c].get(name, {}).get(key) for c in labels]
            if all(v is None for v in ys):
                continue
            ax.plot(x, ys, style, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(" (", "\n(") for c in labels], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("JEPLO fine-tune: evaluated checkpoints (64 envs x 20 s, seed 1; training logs were not kept)",
                 fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="outputs/scratch/s12/b/jeplo")
    parser.add_argument("--out", default="outputs/videos/2026-11-27_s14/finetune_evidence.png")
    parser.add_argument("--report", default="outputs/videos/2026-11-27_s14/finetune_evidence.md")
    args = parser.parse_args(argv)
    rows = load(Path(args.dir))
    note = noise_note(rows)
    chart = plot(rows, Path(args.out))
    lines = ["# Fine-tune evidence (item 7, step 1)", "",
             "The training logs (TensorBoard event files) from the resumed run were NOT kept: the run directory lived on",
             "the session-12 training VM and only the checkpoints, the evaluation records and the reports were copied",
             "out. What follows is therefore measured from the three evaluated checkpoints, not plotted from a learning",
             "curve.", "", note, "",
             "| checkpoint | arm | falls | falls/env-s | mean err (m/s) | p95 (m/s) | achieved (m/s) | >8 Hz front/rear "
             "| attitude p99 (rad/s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for checkpoint in ORDER:
        for arm in ("arm off", "arm on"):
            cell = rows.get(checkpoint, {}).get(arm)
            if not cell:
                continue
            lines.append(
                f"| {checkpoint} | {arm} | {cell['falls']} | {cell['death_rate_per_env_s']} | {cell['mean_err_mps']} | "
                f"{cell['p95_err_mps']} | {cell['mean_actual_mps']} | {cell['front_over_rear']} | "
                f"{cell['attitude_p99_radps']:.2f} |")
    lines += ["", f"Plot: `{chart}`" if chart else "Plot: not produced (matplotlib unavailable)"]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
