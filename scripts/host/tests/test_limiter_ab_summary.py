"""The limiter A/B card must count falls and wall penetration per mode, and must not invent penetration it did not
measure: without the audit file the field is null and the line says so.
"""

from __future__ import annotations

import json

import limiter_ab_summary as ab
import numpy as np


def make_run(root, *, mode: str, seed: int, net_m: float, fallen: bool, audit: dict | None,
             stops_reached: int = 3) -> None:
    run = root / f"{mode}_seed{seed}"
    run.mkdir(parents=True)
    n = 200
    dt = 0.02
    t = np.arange(n) * dt
    pose = np.zeros((n, 7), dtype=np.float32)
    pose[:, 0] = 1.0 + net_m * (t / t[-1]) * 4.0      # fast enough to count as moving
    pose[:, 1] = 1.0
    pose[:, 6] = 1.0
    np.savez_compressed(run / "tour.npz", t=t.astype(np.float32), pose_xyzw=pose,
                        fallen=np.full(n, fallen, dtype=bool),
                        cmd=np.stack([np.full(n, 0.5), np.zeros(n), np.zeros(n)], axis=1).astype(np.float32),
                        goals_xy=np.array([[5.0, 1.0]], dtype=np.float32), reached=np.array([True]))
    (run / "tour.json").write_text(json.dumps({
        "stops": [{"missed": index >= stops_reached} for index in range(3)]}), encoding="utf-8")
    if audit is not None:
        (run / "penetration_audit.json").write_text(json.dumps(audit), encoding="utf-8")


def test_falls_and_penetration_are_counted_per_mode(tmp_path):
    make_run(tmp_path, mode="off", seed=0, net_m=6.0, fallen=True,
             audit={"penetrating_steps": 30, "steps": 200, "share": 0.15, "max_depth_m": 0.12})
    make_run(tmp_path, mode="off", seed=1, net_m=7.0, fallen=False, audit=None)
    make_run(tmp_path, mode="on", seed=0, net_m=6.5, fallen=False,
             audit={"penetrating_steps": 4, "steps": 200, "share": 0.02, "max_depth_m": 0.05})
    report = ab.aggregate(tmp_path)
    off, on = report["modes"]["off"], report["modes"]["on"]
    assert off["runs"] == 2 and on["runs"] == 1
    assert off["falls"] == 1 and on["falls"] == 0
    assert off["penetration_steps"] == 30 and on["penetration_steps"] == 4
    assert off["unaudited_runs"] == 1, "the run without an audit must be reported, not silently counted as clean"
    assert on["penetration_share"] == 0.02
    line = ab.one_line(report)
    assert "limiter off" in line and "limiter on" in line
    assert "1 falls in 2 runs" in line


def test_an_unaudited_mode_says_so_instead_of_claiming_zero(tmp_path):
    make_run(tmp_path, mode="off", seed=0, net_m=6.0, fallen=False, audit=None)
    report = ab.aggregate(tmp_path)
    assert report["modes"]["off"]["penetration_steps"] is None
    assert "not audited" in ab.one_line(report)


def test_missing_runs_are_an_error(tmp_path):
    assert ab.main(["--root", str(tmp_path)]) == 1
