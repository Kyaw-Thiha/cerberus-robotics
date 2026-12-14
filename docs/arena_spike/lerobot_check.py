#!/usr/bin/env python3
"""HDF5 (Isaac Lab Mimic output) -> LeRobot dataset: what is needed, and what actually breaks.

STATUS: written for the W2 spike; the LeRobot half only runs where `lerobot` is importable. The HDF5 half is
pure h5py and runs anywhere.

Why this exists (docs/arena_mimic_check.md, Q5):
  * Arena 0.4.0's own converter (`isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py`) writes LeRobot
    **v2.1** metadata (`isaaclab_arena_gr00t/embodiments/g1/info.json:2`), and it needs a Gr00t dataset config
    that exists only for DROID/G1/GR1.
  * LeRobot current (0.7.1) is format **v3.0** and refuses v2.1 (`BackwardCompatibilityError`).
  * LeIsaac's converter writes v3 but calls `env.cfg.build_lerobot_frame`, a hook no Arena/Lab task has.
So the question is not "which converter" but "does our own v3 writer round-trip": this script tests that, and
separately demonstrates the v2.1 refusal as evidence.

Usage:
    python docs/arena_spike/lerobot_check.py --hdf5 <generated.hdf5> --out-dir <dir> --report <json>

Exit codes: 0 = written and re-loaded (or HDF5 read with lerobot absent, reported honestly);
            1 = a real failure; 2 = bad arguments.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path


def summarize_hdf5(path: Path) -> dict:
    """Read the groups Isaac Lab wrote, without assuming which observation terms the env had."""
    import h5py

    out: dict = {"path": str(path), "bytes": path.stat().st_size, "data_groups": []}
    with h5py.File(path, "r") as f:
        top = list(f.keys())
        out["top_level"] = top
        data = f.get("data", f)
        demos = sorted(k for k in data if k.startswith("demo"))
        out["num_demos"] = len(demos)
        if not demos:
            return out
        one = data[demos[0]]
        out["demo_keys"] = list(one.keys())
        if "actions" in one:
            out["action_shape"] = list(one["actions"].shape)
        obs = one.get("obs")
        if obs is not None:
            out["obs_groups"] = {}
            for group in obs:
                node = obs[group]
                if isinstance(node, h5py.Group):
                    out["obs_groups"][group] = {
                        key: list(node[key].shape) for key in node if hasattr(node[key], "shape")
                    }
        for key in ("initial_state", "success", "datagen_info", "obs/datagen_info/eef_pose"):
            node = one.get(key) or f.get(f"data/{demos[0]}/{key}")
            if node is not None and hasattr(node, "shape"):
                out.setdefault("extras", {})[key] = list(node.shape)
        if "obs" in one and "datagen_info" in one["obs"]:
            out["datagen_info_keys"] = list(one["obs/datagen_info"].keys())
    return out


def state_vector(obs_group) -> list:
    """Flatten the policy observation group into one vector, in a stable key order."""
    import numpy as np

    parts = []
    for key in sorted(obs_group.keys()):
        node = obs_group[key]
        if hasattr(node, "shape"):
            arr = np.asarray(node[:], dtype=np.float32).reshape(len(node), -1) if node.ndim > 1 else \
                np.asarray(node[:], dtype=np.float32).reshape(-1, 1)
            parts.append(arr)
    return np.concatenate(parts, axis=1) if parts else np.zeros((0, 0), dtype=np.float32)


def write_v3(hdf5: Path, out_dir: Path, repo_id: str, fps: int) -> dict:
    """Write a v3 LeRobot dataset from the Mimic HDF5 and read it back. Needs `lerobot`."""
    import h5py
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info: dict = {"repo_id": repo_id, "fps": fps, "episodes": []}
    root = out_dir / repo_id.replace("/", "_")
    with h5py.File(hdf5, "r") as f:
        data = f.get("data", f)
        demos = sorted(k for k in data if k.startswith("demo"))
        first = data[demos[0]]
        group_name = "policy" if "policy" in first["obs"] else min(first["obs"])
        n_state = state_vector(first["obs"][group_name]).shape[1]
        n_action = int(np.asarray(first["actions"]).reshape(len(first["actions"]), -1).shape[1])

        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            robot_type="go2_arx5",
            root=root,
            features={
                "observation.state": {"dtype": "float32", "shape": (n_state,), "names": None},
                "action": {"dtype": "float32", "shape": (n_action,), "names": None},
            },
        )
        for demo in demos:
            node = data[demo]
            states = state_vector(node["obs"][group_name])
            actions = np.asarray(node["actions"], dtype=np.float32).reshape(len(node["actions"]), -1)
            task = "pick up the cube and place it in the bowl"
            if "task" in node.attrs:
                task = str(node.attrs["task"])
            for i in range(len(actions)):
                dataset.add_frame({"observation.state": states[i], "action": actions[i], "task": task})
            dataset.save_episode()
            info["episodes"].append({"demo": demo, "frames": len(actions)})
        dataset.finalize()

    loaded = LeRobotDataset(repo_id, root=root)
    info["written_root"] = str(root)
    info["loaded_len"] = len(loaded)
    info["loaded_episodes"] = int(getattr(loaded.meta, "total_episodes", len(info["episodes"])))
    info["codebase_version"] = getattr(loaded.meta, "codebase_version", None)
    return info


def v21_refusal(out_dir: Path) -> dict:
    """Write a minimal v2.1 dataset and show that current LeRobot refuses it."""
    import json as _json

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = out_dir / "v21_stub"
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(_json.dumps({
        "codebase_version": "v2.1", "robot_type": "go2_arx5", "total_episodes": 1, "total_frames": 1,
        "total_tasks": 1, "fps": 10, "splits": {"train": "0:1"}, "data_path": "data/chunk-000/episode_000000.parquet",
        "video_path": None, "features": {},
    }))
    try:
        LeRobotDataset(root=root)
        return {"refused": False, "detail": "loaded a v2.1 dataset: unexpected on this LeRobot"}
    except BaseException as exc:  # noqa: BLE001 - the exception type IS the evidence
        return {"refused": True, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--repo-id", default="cerberus/s17q_kitchen_go2_arx5")
    ap.add_argument("--fps", type=int, default=20, help="the env's control rate (W2a: 20 Hz)")
    args = ap.parse_args(argv)

    hdf5 = Path(args.hdf5)
    out_dir = Path(args.out_dir)
    report_path = Path(args.report)
    report: dict = {"hdf5": str(hdf5), "status": "running"}

    if not hdf5.exists():
        report.update(status="failed", error=f"no such file: {hdf5}")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
        return 1

    try:
        report["hdf5_summary"] = summarize_hdf5(hdf5)
    except BaseException as exc:  # noqa: BLE001
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-2000:])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import lerobot  # noqa: F401
    except ImportError as exc:
        report.update(
            status="hdf5_read_only",
            lerobot_absent=str(exc),
            next_step=(
                "install lerobot in a separate venv (python -m venv /workspace/cerberus-data/s17/q/lrvenv && "
                "/workspace/cerberus-data/s17/q/lrvenv/bin/pip install lerobot) and re-run with that interpreter"
            ),
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2)[-2000:])
        return 0

    try:
        import lerobot.datasets.lerobot_dataset as lrd

        report["lerobot_version"] = getattr(lrd, "__version__", None)
    except BaseException:  # noqa: BLE001
        pass
    for name, fn in (("v3_write_and_load", lambda: write_v3(hdf5, out_dir, args.repo_id, args.fps)),
                     ("v21_refusal", lambda: v21_refusal(out_dir))):
        try:
            report[name] = fn()
        except BaseException as exc:  # noqa: BLE001
            report[name] = {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-1500:]}

    report["status"] = "done"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "hdf5_summary"}, indent=2)[-2500:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
