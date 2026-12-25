#!/usr/bin/env python3
"""J7 ACT timing on the box HOST in its own venv (~/venv_act): timing only, no simulator.

Bootstrap (unless --dry-run): create ~/venv_act if missing, install the pinned laptop test
environment (torch/torchvision without +cpu so the host gets the CUDA wheel), import check
(torch.cuda.is_available()), then timing.

Data: J6 skill HDF5s if any successful episode exists; otherwise synthetic episodes
(10 episodes x 300 frames at 384 px, random textured images) with demo_source="synthetic".
Training step: same forward/backward/clip/optimizer/scheduler/autocast path as LeRobot's
update_policy; measures `seconds_per_step` (compute only) and `wall_seconds_per_step` (total after
warm-up / steps, including data loading).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Pinned to the laptop test environment that passed the S25 ACT CPU tests (scratch/act_reqs.txt).
# torch/torchvision drop the local "+cpu" suffix so the box host installs the CUDA build of the
# same version; the import check must report torch.cuda.is_available() == True before timing.
ACT_REQS = """accelerate==1.16.0
anyio==4.16.0
attrs==26.1.0
av==15.1.0
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
datasets==5.2.0
diffusers==0.43.0
dill==0.4.1
draccus==0.11.6
einops==0.8.2
Farama-Notifications==0.0.6
filelock==4.6.1
fsspec==2026.9.0
gymnasium==1.4.0
h11==0.16.0
h5py==3.16.0
hf-xet==1.8.2
httpcore2==2.18.1
httpx2==2.18.1
huggingface_hub==2.8.0
idna==3.22
importlib_metadata==10.2.0
iniconfig==2.3.1
Jinja2==3.1.6
jsonlines==4.0.0
lazy-importer==0.1.0
lerobot==0.7.1
MarkupSafe==3.0.3
mergedeep==1.3.4
mpmath==1.3.0
multiprocess==0.70.19
mypy_extensions==1.2.0
networkx==3.7
numpy==2.5.5
opencv-python-headless==5.1.0.95
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pluggy==1.7.0
psutil==7.2.2
pyarrow==26.0.1
Pygments==2.21.0
pytest==9.2.0
python-dateutil==4.0.0
pyvers==0.2.3
PyYAML==6.0.5
regex==2026.12.19
requests==2.34.2
safetensors==0.8.0
setuptools==78.1.0
sympy==1.14.0
tensordict==0.16.0
termcolor==3.4.0
toml==0.10.2
torch==2.15.0
torchvision==0.29.2
tqdm==4.70.2
truststore==0.10.5
typing-inspect==0.9.0
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.1
xxhash==4.1.0
zipp==4.1.2
"""


def _write_fake_hdf5(path: Path, skill: str, resolution: int, frames: int = 4) -> None:
    """Fake HDF5 written by the real skill_runner writer (for CPU dry-run)."""
    import h5py
    import numpy as np

    from policy.manipulation.datasets.obs_spec import load_observation_spec
    from policy.manipulation.demo_collection import skill_runner

    spec = load_observation_spec(skill=skill, image_resolution=[resolution, resolution])
    n = int(frames)
    joint_pos = np.zeros((n, 20), dtype=np.float32)
    joint_pos[:, spec["runtime_joint_order"].index("joint2")] = 1.4
    payload = {
        "actions": np.zeros((n, 7), dtype=np.float32),
        "actions_full": np.zeros((n, 10), dtype=np.float32),
        "obs": {
            "joint_pos": joint_pos,
            "joint_vel": np.zeros((n, 20), dtype=np.float32),
            "eef_pos": np.zeros((n, 3), dtype=np.float32),
            "eef_quat": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            "gripper_pos": np.full((n, 2), 0.044, dtype=np.float32),
        },
        "camera_obs": {"wrist_cam_rgb": np.zeros((n, resolution, resolution, 3), dtype=np.uint8)},
        "initial_state": {"articulation": {"robot": {"root_pose": np.array([[0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0]],
                                                                             dtype=np.float32)}}},
        "states": {"articulation": {"robot": {
            "joint_position": joint_pos,
            "joint_velocity": np.zeros((n, 20), dtype=np.float32),
        }}},
        "predicate_version": f"{skill}_v1",
        "skill": skill,
    }
    dt = float(spec["env"]["control_dt_s"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["skill"] = skill
        f.attrs["label"] = skill_runner.LABEL
        f.attrs["study_data"] = False
        for ep in range(2):
            skill_runner.write_episode_group(
                f, f"demo_{ep}", payload, seed=100 + ep, env_id=f"cerberus_{skill}_v1",
                control_dt_s=dt,
            )


def _textured_frame(rng, resolution: int, shift: int, blocks: int = 24):
    """Random textured image (blocky texture + pixel noise) so video coding is not trivial."""
    import numpy as np

    grid = (np.arange(resolution) * blocks // resolution).astype(np.int32)
    tiles = rng.integers(0, 256, size=(blocks, blocks, 3), dtype=np.uint8)
    tiles = np.roll(tiles, shift=shift % blocks, axis=1)
    base = tiles[grid][:, grid].astype(np.int16)
    noise = rng.integers(-24, 25, size=(resolution, resolution, 3), dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _write_synthetic_hdf5(path: Path, skill: str, resolution: int, *, episodes: int = 10,
                          frames: int = 300, seed: int = 20261225) -> dict:
    """Realistic-size synthetic skill episodes: 10 x 300 frames at 384 px, random texture."""
    import h5py
    import numpy as np

    from policy.manipulation.datasets.obs_spec import load_observation_spec
    from policy.manipulation.demo_collection import skill_runner

    spec = load_observation_spec(skill=skill, image_resolution=[resolution, resolution])
    dt = float(spec["env"]["control_dt_s"])
    n = int(frames)
    rng = np.random.default_rng(int(seed))
    joint_names = spec["runtime_joint_order"]
    arm_cols = [joint_names.index(j) for j in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")]
    t = np.arange(n, dtype=np.float32) * dt
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with h5py.File(path, "w") as f:
        f.attrs["skill"] = skill
        f.attrs["label"] = skill_runner.LABEL
        f.attrs["study_data"] = False
        f.attrs["demo_source"] = "synthetic"
        for ep in range(int(episodes)):
            joint_pos = np.zeros((n, len(joint_names)), dtype=np.float32)
            for k, col in enumerate(arm_cols):
                joint_pos[:, col] = 0.4 * np.sin(2.0 * np.pi * (0.3 + 0.05 * k) * t + ep + k)
            gripper = np.full((n, 2), 0.044, dtype=np.float32)
            gripper[n // 2:] = 0.022
            eef = np.stack([0.4 + 0.05 * np.sin(t + ep), 0.1 * np.cos(t), 0.3 + 0.02 * np.sin(2 * t)], axis=1)
            frames_arr = np.empty((n, resolution, resolution, 3), dtype=np.uint8)
            for i in range(n):
                frames_arr[i] = _textured_frame(rng, resolution, shift=i // 5 + ep * 3)
            payload = {
                "actions": np.concatenate([eef, np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
                                           gripper.mean(axis=1, keepdims=True)], axis=1)[:, :7].astype(np.float32),
                "actions_full": np.zeros((n, 10), dtype=np.float32),
                "obs": {
                    "joint_pos": joint_pos,
                    "joint_vel": np.zeros((n, len(joint_names)), dtype=np.float32),
                    "eef_pos": eef.astype(np.float32),
                    "eef_quat": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
                    "gripper_pos": gripper,
                },
                "camera_obs": {"wrist_cam_rgb": frames_arr},
                "initial_state": {"articulation": {"robot": {
                    "root_pose": np.array([[0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)}}},
                "states": {"articulation": {"robot": {
                    "joint_position": joint_pos,
                    "joint_velocity": np.zeros((n, len(joint_names)), dtype=np.float32),
                }}},
                "predicate_version": f"{skill}_v1",
                "skill": skill,
            }
            skill_runner.write_episode_group(
                f, f"demo_{ep}", payload, seed=100 + ep, env_id=f"cerberus_{skill}_v1",
                control_dt_s=dt,
            )
            ep_group = f[f"data/demo_{ep}"]
            ep_group.attrs["data_source"] = "synthetic"
            ep_group.attrs["success"] = True
    return {"path": str(path), "episodes": int(episodes), "frames_per_episode": n,
            "resolution": int(resolution), "control_dt_s": dt, "seed": int(seed)}


def _count_successful_episodes(hdf5_paths: list[Path]) -> int:
    import h5py

    total = 0
    for path in hdf5_paths:
        try:
            with h5py.File(path, "r") as f:
                data = f["data"]
                for key in data:
                    if key.startswith("demo") and bool(data[key].attrs.get("success", True)):
                        total += 1
        except Exception:  # noqa: BLE001 - unreadable HDF5 counts as no demos
            continue
    return total


def _gpu_utilization_sampler(stop: threading.Event, samples: list[float]) -> None:
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            ).stdout.strip().splitlines()
            for line in out:
                if line.strip():
                    samples.append(float(line.strip().split()[0]))
        except Exception:  # noqa: BLE001 - GPU sampling is best effort
            pass
        stop.wait(0.5)


def _import_check(device: str, venv: Path | None) -> dict:
    import torch

    cuda = bool(torch.cuda.is_available())
    info = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "venv": str(venv) if venv else None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_cuda_available": cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if cuda else None,
        "device_count": int(torch.cuda.device_count()) if cuda else 0,
        "driver": None,
    }
    try:
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return info


def _run_training(dataset_root: Path, *, resolution: int, steps: int, warmup: int,
                  batch_size: int, num_workers: int, device: str, seed: int,
                  policy_config_path: Path, mixed_precision: str = "no") -> dict:
    import numpy as np
    import torch
    from accelerate import Accelerator
    from torch.utils.data import DataLoader

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from policy.manipulation.algorithms.training_configs import (
        load_training_config,
        make_lerobot_policy_config,
    )

    torch.manual_seed(int(seed))
    dataset = LeRobotDataset(repo_id="local/skill_timing", root=str(dataset_root))
    loader = DataLoader(
        dataset, batch_size=int(batch_size), shuffle=True, num_workers=int(num_workers),
        prefetch_factor=4 if int(num_workers) > 0 else None,
        persistent_workers=int(num_workers) > 0, drop_last=True,
    )
    cfg = load_training_config(policy_config_path)
    policy_cfg = make_lerobot_policy_config(cfg)
    policy_cfg.device = device
    policy = ACTPolicy(policy_cfg).to(device)
    # Same optimizer/scheduler construction as lerobot's train loop (policy training presets).
    opt_preset = policy_cfg.get_optimizer_preset()
    optimizer = opt_preset.build(policy.get_optim_params())
    grad_clip_norm = float(opt_preset.grad_clip_norm)
    sched_preset = policy_cfg.get_scheduler_preset()
    lr_scheduler = sched_preset.build(optimizer, int(steps)) if sched_preset is not None else None
    accelerator = Accelerator(mixed_precision=str(mixed_precision), gradient_accumulation_steps=1)
    prepare_items = [policy, optimizer, loader]
    if lr_scheduler is not None:
        prepare_items.append(lr_scheduler)
    prepared = accelerator.prepare(*prepare_items)
    policy, optimizer, loader = prepared[0], prepared[1], prepared[2]
    lr_scheduler = prepared[3] if lr_scheduler is not None else None
    chunk = int(policy_cfg.chunk_size)
    gpu_available = device.startswith("cuda") and torch.cuda.is_available()
    if gpu_available:
        torch.cuda.reset_peak_memory_stats()
    samples: list[float] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_gpu_utilization_sampler, args=(stop, samples), daemon=True)
    if gpu_available:
        sampler.start()
    step_times: list[float] = []
    wall_step_times: list[float] = []
    data_times: list[float] = []
    iterator = iter(loader)
    t_wall_start = None
    t_overall = time.perf_counter()
    try:
        for step in range(int(steps)):
            if step == int(warmup):
                t_wall_start = time.perf_counter()
            t_iter0 = time.perf_counter()
            t_data0 = time.perf_counter()
            try:
                raw = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw = next(iterator)
            t_data = time.perf_counter() - t_data0
            images = raw["observation.images.wrist"].to(device=device, dtype=torch.float32)
            state = raw["observation.state"].to(device=device, dtype=torch.float32)
            action = raw["action"].to(device=device, dtype=torch.float32)
            # Shape only (timing job): tile the recorded action to the policy's action chunk.
            action_chunk = action.unsqueeze(1).expand(-1, chunk, -1).contiguous()
            batch = {
                "observation.images.wrist": images,
                "observation.state": state,
                "action": action_chunk,
                "action_is_pad": torch.zeros((action_chunk.shape[0], chunk), dtype=torch.bool, device=device),
            }
            t0 = time.perf_counter()
            # Same step body as lerobot.scripts.lerobot_train.update_policy.
            policy.train()
            with accelerator.accumulate(policy):
                with accelerator.autocast():
                    loss, _info = policy(batch)
                accelerator.backward(loss)
                if accelerator.sync_gradients and grad_clip_norm > 0:
                    accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad()
                if lr_scheduler is not None:
                    lr_scheduler.step()
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                unwrapped = accelerator.unwrap_model(policy, keep_fp32_wrapper=True)
                if hasattr(unwrapped, "update"):
                    unwrapped.update()
            if gpu_available:
                torch.cuda.synchronize()
            t_step = time.perf_counter() - t0
            t_wall_step = time.perf_counter() - t_iter0
            if step >= int(warmup):
                step_times.append(t_step)
                wall_step_times.append(t_wall_step)
                data_times.append(t_data)
    finally:
        stop.set()
        if gpu_available:
            sampler.join(timeout=2.0)
    elapsed = time.perf_counter() - t_overall
    n_timed = max(int(steps) - int(warmup), 0)
    arr = np.asarray(step_times, dtype=float)
    wall_arr = np.asarray(wall_step_times, dtype=float)
    data_arr = np.asarray(data_times, dtype=float)
    wall_total_after_warmup = (time.perf_counter() - t_wall_start) if t_wall_start is not None else None
    wall_per_step = (wall_total_after_warmup / n_timed) if (wall_total_after_warmup is not None and n_timed) else None
    data_share = float(data_arr.sum() / max(wall_arr.sum(), 1e-9)) if len(wall_arr) else None
    return {
        "steps": int(steps), "warmup_steps": int(warmup), "batch_size": int(batch_size),
        "num_workers": int(num_workers), "resolution": int(resolution),
        "mixed_precision": str(mixed_precision),
        "optimizer": {"name": type(optimizer).__name__, "lr": float(opt_preset.lr),
                      "weight_decay": float(opt_preset.weight_decay), "fused": opt_preset.fused,
                      "grad_clip_norm": grad_clip_norm},
        "lr_scheduler": type(lr_scheduler).__name__ if lr_scheduler is not None else None,
        "seconds_per_step_median": float(np.median(arr)) if len(arr) else None,
        "seconds_per_step_mean": float(arr.mean()) if len(arr) else None,
        "seconds_per_step_p10": float(np.percentile(arr, 10)) if len(arr) else None,
        "seconds_per_step_p90": float(np.percentile(arr, 90)) if len(arr) else None,
        "wall_seconds_per_step": float(wall_per_step) if wall_per_step is not None else None,
        "wall_seconds_per_step_median": float(np.median(wall_arr)) if len(wall_arr) else None,
        "wall_seconds_per_step_p90": float(np.percentile(wall_arr, 90)) if len(wall_arr) else None,
        "wall_total_seconds_after_warmup": float(wall_total_after_warmup) if wall_total_after_warmup is not None else None,
        "data_loading_share": data_share,
        "data_loading_seconds_median": float(np.median(data_arr)) if len(data_arr) else None,
        "peak_gpu_memory_gb": (float(torch.cuda.max_memory_allocated()) / 1e9) if gpu_available else None,
        "gpu_utilization_pct_mean": float(np.mean(samples)) if samples else None,
        "gpu_utilization_pct_max": float(np.max(samples)) if samples else None,
        "total_seconds": float(elapsed),
        "n_timed": int(len(arr)),
    }


def _requirements_file(venv: Path) -> Path:
    path = venv / "act_reqs.txt"
    if not path.exists() or path.read_text() != ACT_REQS:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ACT_REQS)
    return path


def ensure_host_venv(venv: Path, *, log=print) -> Path:
    """Create the host venv if missing and install the pinned requirements; return its python."""
    venv = venv.expanduser()
    py = venv / "bin" / "python"
    digest = hashlib.sha256(ACT_REQS.encode()).hexdigest()
    stamp = venv / ".act_reqs_sha256"
    if py.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        log(f"[j7] using existing venv {venv}")
        return py
    if not py.exists():
        log(f"[j7] creating venv {venv}")
        res = subprocess.run(["python3.12", "-m", "venv", str(venv)], capture_output=True, text=True)
        if res.returncode != 0:
            log(f"[j7] python3.12 -m venv failed: {res.stderr.strip()}; installing python3.12-venv")
            apt = ["apt-get", "-y", "install", "python3.12-venv"]
            if os.geteuid() != 0:
                apt = ["sudo", "-n"] + apt
            for cmd in (["apt-get", "update"] if os.geteuid() == 0 else ["sudo", "-n", "apt-get", "update"], apt):
                subprocess.run(cmd, check=True)
            subprocess.run(["python3.12", "-m", "venv", str(venv)], check=True)
    req = _requirements_file(venv)
    log(f"[j7] installing pinned requirements into {venv} (may take a few minutes)")
    subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=False)
    subprocess.run([str(py), "-m", "pip", "install", "-r", str(req)], check=True)
    stamp.write_text(digest + "\n")
    log(f"[j7] requirements installed (sha256 {digest[:12]})")
    return py


def run(args: argparse.Namespace) -> int:
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else work / "runs" / "J7" / "act_timing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return _run_dry(args, work, out)
    venv = Path(args.venv).expanduser()
    if not args.skip_bootstrap:
        py = ensure_host_venv(venv)
        if Path(sys.executable).resolve() != py.resolve():
            cmd = [str(py), str(Path(__file__).resolve()), *sys.argv[1:], "--skip-bootstrap"]
            if "--venv" not in sys.argv and not any(a.startswith("--venv=") for a in sys.argv):
                cmd += ["--venv", str(venv)]
            return subprocess.run(cmd).returncode
    import_check = _import_check(str(args.device), venv)
    print("[j7] import check: " + json.dumps(import_check))
    if str(args.device).startswith("cuda") and not import_check["torch_cuda_available"]:
        err = {"status": "ERROR", "error": "torch.cuda.is_available() is False in the J7 host venv",
               "import_check": import_check, "label": "timing only"}
        out.write_text(json.dumps(err, indent=2, sort_keys=True) + "\n")
        print(json.dumps(err, indent=2, sort_keys=True))
        return 2
    from policy.manipulation.datasets.hdf5_to_lerobot import convert_skill_hdf5_to_lerobot
    from policy.manipulation.datasets.obs_spec import load_observation_spec, selected_camera_resolution

    selected = selected_camera_resolution()
    if args.hdf5:
        hdf5_paths = [Path(p) for p in str(args.hdf5).split(",") if p.strip()]
    else:
        search = Path(args.hdf5_dir) if args.hdf5_dir else work / "runs" / "J6"
        hdf5_paths = sorted(search.rglob("*.hdf5"))
    n_success = _count_successful_episodes(hdf5_paths) if hdf5_paths else 0
    demo_source = "j6_hdf5"
    synthetic_info = None
    if not hdf5_paths or n_success == 0:
        demo_source = "synthetic"
        syn_h5 = work / "runs" / "J7" / "synthetic_demos.hdf5"
        synthetic_info = _write_synthetic_hdf5(
            syn_h5, args.skill, selected, episodes=int(args.synthetic_episodes),
            frames=int(args.synthetic_frames), seed=int(args.seed),
        )
        hdf5_paths = [syn_h5]
        print(f"[j7] no successful J6 demos found ({n_success}); using synthetic episodes: {synthetic_info}")
    policy_cfg = Path(args.policy_config)
    result: dict = {
        "status": "OK", "label": "timing only", "data_role": "timing only",
        "demo_source": demo_source,
        "synthetic": synthetic_info,
        "source_hdf5": [str(p) for p in hdf5_paths],
        "data_note": "actions are realised precise-body commands built from recorded state",
        "selected_resolution": selected, "steps": int(args.steps), "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers), "device": str(args.device), "seed": int(args.seed),
        "policy_config": str(policy_cfg),
        "import_check": import_check,
        "control_rate_hz": float(load_observation_spec(skill=args.skill)["env"]["control_rate_hz"]),
        "control_dt_s": float(load_observation_spec(skill=args.skill)["env"]["control_dt_s"]),
        "loss_call": {
            "same_as_real_train": "policy(batch) under accelerator.autocast(); accelerator.backward; "
                                  "accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm); "
                                  "optimizer.step; zero_grad; lr_scheduler.step; unwrapped policy.update() "
                                  "if present; optimizer/scheduler from ACTConfig presets; Accelerator mixed "
                                  "precision/gradient accumulation as lerobot_train.",
            "differs": [
                "no metrics tracker / logging / checkpoint saving / eval (timing only, weights not saved)",
                "single process, no FSDP/DDP/torchrun",
                "no preprocessor/rename_map/image-augmentation or EMA / sample weighting",
                "action tensor is the recorded action tiled to chunk_size (shape only; no real labels)",
                "warm-up steps excluded; pre-fetch/prepare timing is included in wall_seconds_per_step",
            ],
        },
    }
    roots = {}
    for res, tag in [(selected, "selected"), (int(args.fast_resolution), "fast")]:
        ds_root = work / "runs" / "J7" / f"lerobot_{res}"
        if ds_root.exists() and any(ds_root.iterdir()):
            import shutil

            shutil.rmtree(ds_root)
        conv = convert_skill_hdf5_to_lerobot(
            hdf5_paths, ds_root, repo_id=f"local/skill_timing_{res}",
            skill=args.skill, repeat_to=int(args.repeat_to),
            target_resolution=res if res != selected else None,
        )
        roots[tag] = (ds_root, conv)
    result["datasets"] = {tag: conv for tag, (_root, conv) in roots.items()}
    result["dataset_size_bytes"] = int(roots["selected"][1]["size_bytes"])
    result["timing_selected"] = _run_training(
        roots["selected"][0], resolution=selected, steps=int(args.steps), warmup=int(args.warmup),
        batch_size=int(args.batch_size), num_workers=int(args.num_workers), device=str(args.device),
        seed=int(args.seed), policy_config_path=policy_cfg, mixed_precision=str(args.mixed_precision),
    )
    result["timing_fast"] = _run_training(
        roots["fast"][0], resolution=int(args.fast_resolution), steps=int(args.fast_steps),
        warmup=int(args.warmup), batch_size=int(args.batch_size), num_workers=int(args.num_workers),
        device=str(args.device), seed=int(args.seed), policy_config_path=policy_cfg,
        mixed_precision=str(args.mixed_precision),
    )
    result["seconds_per_step_median"] = result["timing_selected"]["seconds_per_step_median"]
    result["wall_seconds_per_step"] = result["timing_selected"]["wall_seconds_per_step"]
    peaks = [result["timing_selected"]["peak_gpu_memory_gb"], result["timing_fast"]["peak_gpu_memory_gb"]]
    result["peak_gpu_memory_gb"] = max(v for v in peaks if v is not None) if any(v is not None for v in peaks) else None
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _run_dry(args: argparse.Namespace, work: Path, out: Path) -> int:
    import shutil

    from policy.manipulation.datasets.hdf5_to_lerobot import convert_skill_hdf5_to_lerobot
    from policy.manipulation.datasets.obs_spec import selected_camera_resolution

    selected = selected_camera_resolution()
    dry_dir = work / "J7_dry"
    if dry_dir.exists():
        shutil.rmtree(dry_dir)
    h5 = dry_dir / "floor_pick.hdf5"
    _write_fake_hdf5(h5, "floor_pick", selected, frames=2)
    root = dry_dir / "lerobot_floor_pick"
    conv = convert_skill_hdf5_to_lerobot(h5, root, repo_id="local/skill_timing_dry", skill="floor_pick", repeat_to=10)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id="local/skill_timing_dry", root=str(root))
    item = ds[0]
    plan = {
        "status": "DRY_RUN", "label": "timing only", "image_resolution": [selected, selected],
        "demo_source": "synthetic_fake_dry",
        "conversion": conv, "dataset_loaded": True, "episodes": int(ds.num_episodes),
        "frames": int(ds.num_frames), "sample_keys": sorted(k for k in item if k != "task"),
        "planned_steps_384": int(args.steps), "planned_steps_224": int(args.fast_steps),
        "batch_size": int(args.batch_size), "num_workers": int(args.num_workers),
        "policy_config": "policy/manipulation/algorithms/act/skill_vision.yaml",
        "device": str(args.device), "venv": str(Path(args.venv).expanduser()),
        "requirements_pins": len(ACT_REQS.splitlines()),
    }
    out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", default="outputs/s25_status/queue")
    ap.add_argument("--out", default=None, help="result JSON path")
    ap.add_argument("--hdf5", default=None, help="comma-separated HDF5 paths (default: search --hdf5-dir)")
    ap.add_argument("--hdf5-dir", default=None)
    ap.add_argument("--skill", default="floor_pick")
    ap.add_argument("--policy-config", default="policy/manipulation/algorithms/act/skill_vision.yaml")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--fast-steps", type=int, default=300)
    ap.add_argument("--fast-resolution", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--repeat-to", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mixed-precision", default="no", choices=("no", "fp16", "bf16"))
    ap.add_argument("--venv", default="~/venv_act")
    ap.add_argument("--synthetic-episodes", type=int, default=10)
    ap.add_argument("--synthetic-frames", type=int, default=300)
    ap.add_argument("--skip-bootstrap", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true")
    return ap


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
