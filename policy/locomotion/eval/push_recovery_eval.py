# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
#
# Push-recovery eval sweep. Loads a trained
# checkpoint, runs it against a magnitude x trials_per_cell grid of one-shot
# horizontal pushes (see push_recovery_event.py), and writes a per-cell
# success-rate CSV that plot_push_recovery.py turns into the curve.
#
# One env per trial (not one env replayed many times) -- num_envs =
# len(magnitudes) * len(terrain_levels or [None]) * trials_per_cell, each
# pinned to one (magnitude, terrain_level) cell for its whole (single)
# episode. See the design discussion in this session: this matches how
# Rudin/Hwangbo's own published push-tests work (many independent trials
# under fixed conditions), and is much simpler to grade correctly than
# per-env retry bookkeeping.
#
# Terrain difficulty is a second axis, orthogonal to magnitude (--terrain_levels,
# a Rough task only -- Flat has no difficulty grid). Each env is pinned to a
# specific TerrainImporter difficulty row directly, bypassing the adaptive
# terrain_levels curriculum used during training/play: right after gym.make
# (before RslRlVecEnvWrapper, which resets on construction) we overwrite
# terrain.terrain_levels/.terrain_types and recompute terrain.env_origins --
# InteractiveScene.env_origins is a live property reading straight off the
# TerrainImporter, so this takes effect at that first reset. See
# TerrainImporter.update_env_origins in Isaac Lab's own source for the same
# indexing pattern (terrain_origins[level, type]).

"""Run the push-recovery eval sweep against a trained checkpoint."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from policy.locomotion.eval import push_recovery_jeplo as jeplo_push  # isort: skip
from common.cerberus_compat.rsl_rl_compat import load_cli_args  # isort: skip
from policy.cli_common import add_launcher_args, add_platform_args  # isort: skip
from policy.locomotion.core.arm_payload import add_arm_payload_from_args  # isort: skip

# Isaac Lab's RSL-RL cli_args (scripts dir on Lab 2.3.2, isaaclab_rl.entrypoints.backends on Lab 3.0).
cli_args = load_cli_args()

parser = argparse.ArgumentParser(description="Push-recovery eval sweep for a trained Cerberus checkpoint.")
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Raw gym task id override -- bypasses --platform/--terrain. Its Play variant's "
    "randomization-off settings apply.",
)
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
add_platform_args(parser)
parser.set_defaults(terrain="flat")
parser.add_argument(
    "--magnitudes",
    type=str,
    default="0,40,80,120,160,200",
    help="Comma-separated push force magnitudes in N.",
)
parser.add_argument("--trials_per_cell", type=int, default=100, help="Independent trials per grid cell.")
parser.add_argument(
    "--terrain_levels",
    type=str,
    default=None,
    help="Comma-separated terrain difficulty row indices (0=easiest) to stratify against, orthogonal to "
    "--magnitudes. Requires a Rough task with a generator terrain (its TerrainImporter.terrain_origins grid). "
    "Omit for a Flat, magnitude-only sweep.",
)
parser.add_argument("--push_time_s", type=float, default=3.0, help="Simulation time the push fires at.")
parser.add_argument("--window_s", type=float, default=3.0, help="Post-push window to judge recovery over.")
parser.add_argument("--sustain_s", type=float, default=1.0, help="Tail of the window tracking error must stay low for.")
parser.add_argument("--roll_pitch_bound_deg", type=float, default=30.0, help="Max |roll|/|pitch| at window end.")
parser.add_argument(
    "--tracking_error_threshold", type=float, default=0.3, help="Max base_velocity/error_vel_xy (m/s) to count as recovered."
)
parser.add_argument(
    "--min_command_speed_mps",
    type=float,
    default=0.5,
    help="Floor applied to each trial's sampled xy velocity-command magnitude (direction preserved when "
    "defined, else a fixed random direction). Without this, the standard Uniform(-1,1) command distribution "
    "(plus its explicit 2%% 'standing' envs) can hand a trial a near-zero/zero command for its whole one-shot "
    "episode, which then trivially 'passes' without ever attempting real motion -- a measurement artifact, "
    "not a genuine recovery. Set to 0 to disable and use the raw sampled command.",
)
parser.add_argument("--output", type=str, default=None, help="Output CSV path (default: eval/results/<timestamp>.csv).")
parser.add_argument(
    "--policy_onnx",
    type=str,
    default=None,
    help="Evaluate this .onnx export instead of loading a checkpoint through rsl-rl (onnxruntime). "
    "Needed for checkpoints from a retired rsl-rl line: the September Go2 candidates are legacy rsl-rl "
    "3.x files that the GA stack refuses to load.",
)
parser.add_argument(
    "--contract_reference",
    type=str,
    default=None,
    help="A past run directory (its params/env.yaml + agent.yaml) or a params/ dir. Prints a field-by-field "
    "contract comparison (observation order/dim, action scale, control rate, command ranges, normalizer) "
    "before any eval numbers, and aborts on a mismatch unless --allow_contract_mismatch is passed.",
)
parser.add_argument(
    "--allow_contract_mismatch",
    action="store_true",
    default=False,
    help="Evaluate even when the contract check reports a mismatch (the numbers are then not comparable "
    "to the reference run -- only useful for a deliberate A/B of the mismatch itself).",
)
parser.add_argument(
    "--contract_report",
    type=str,
    default=None,
    help="Where to write the contract-check table (default: <output>_contract.txt).",
)
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# The v6 image family dies at startup when cameras are disabled (docs/archive.md: "every launch without
# it died within ~1 s at startup"). Nothing here renders, but the flag has to be on.
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import json
import math
from datetime import datetime, timezone

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import policy.locomotion  # noqa: F401  -- registers the Cerberus Go2 tasks
from common.cerberus_compat.isaac_data import as_tensor
from common.cerberus_compat.rsl_rl_compat import (
    CheckpointFormatError,
    check_checkpoint_format,
    hydra_task_config,
    make_runner,
)
from policy.cli_common import resolve_task_id
from policy.locomotion.core.platforms.registry import get_platform
from policy.locomotion.core.push_disturbance_cfg import IMPULSE_DURATION_S
from policy.locomotion.core.push_impulse_event import clear_expired_push_impulses
from policy.locomotion.core.script_utils import checkpoints_root
from policy.locomotion.core.terrain_pinning import (
    pin_terrain,
    sub_terrain_type_for_column,
)
from policy.locomotion.eval import contract_check
from policy.locomotion.eval.policy_io import select_policy_obs
from policy.locomotion.eval.push_recovery_event import apply_single_push


def _load_onnx_policy(path: str, device: str):
    """Wrap an exported ``.onnx`` policy as ``obs -> actions`` on ``device``.

    Used when a checkpoint is in a retired rsl-rl format: the weights are fine, only the container is
    stale, and the sibling ``.onnx`` export carries the same actor. The September export has no
    observation normaliser (``actor_obs_normalization: false``), so raw observations go straight in --
    which is why the contract check runs first and reports the normaliser field.
    """
    import numpy as np
    import onnxruntime as ort
    import torch

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.startswith("cuda")
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(path, providers=providers)
    inputs = [i.name for i in session.get_inputs()]
    if len(inputs) != 1:
        raise RuntimeError(f"{path}: expected exactly one ONNX input (observations), got {inputs}")
    input_name = inputs[0]
    input_shape = session.get_inputs()[0].shape
    output_names = [o.name for o in session.get_outputs()]
    print(f"[INFO]: ONNX policy {path} input={input_name} shape={input_shape} outputs={output_names}")

    # rsl-rl 3.x exported with a FIXED batch of one (checked: the 2026-09-08 export rejects a
    # 3-row batch, "index 0 Got: 3 Expected: 1"). Isaac Lab evaluates thousands of envs at once, so
    # a fixed-batch model has to be fed row by row; a dynamic batch is used as-is.
    fixed_batch = input_shape[0] if input_shape and isinstance(input_shape[0], int) else None
    if fixed_batch is not None:
        print(f"[INFO]: ONNX export has a fixed batch of {fixed_batch}; feeding it row by row")

    printed_input = []

    def policy(obs):
        obs = select_policy_obs(obs)
        if not printed_input:
            printed_input.append(True)
            print(f"[INFO]: policy input: {type(obs).__name__} shape={getattr(obs, 'shape', None)}")
        obs_np = obs.detach().cpu().numpy().astype(np.float32)
        if fixed_batch is None or obs_np.shape[0] == fixed_batch:
            out = session.run(output_names, {input_name: obs_np})[0]
        else:
            rows = [
                session.run(output_names, {input_name: obs_np[i : i + 1]})[0] for i in range(obs_np.shape[0])
            ]
            out = np.concatenate(rows, axis=0)
        return torch.as_tensor(out, dtype=torch.float32, device=obs.device)

    policy.onnx_path = path
    policy.onnx_input_shape = input_shape
    return policy


def _load_policy(env, agent_cfg, resume_path: str):
    """Load the eval policy: rsl-rl runner first, ONNX export as the documented fallback.

    Returns (policy, info) where info records which path worked -- the parity report needs that.
    Raises the original error when neither path can produce a policy, rather than evaluating a
    silently wrong one.

    Scope note: the ONNX fallback lives here only. The showcase/play scripts still load strictly
    through rsl-rl, so a September (legacy rsl-rl 3.x) checkpoint cannot be used with them on the GA
    stack -- use the GA-trained checkpoint for videos, or evaluate through this script.
    """
    if args_cli.policy_onnx:
        print("[INFO]: --policy_onnx given; bypassing the rsl-rl loader entirely")
        return _load_onnx_policy(args_cli.policy_onnx, env.unwrapped.device), {"source": "onnx (explicit)"}

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    try:
        fmt = check_checkpoint_format(resume_path)
        runner = make_runner(env, agent_cfg, log_dir=None, device=agent_cfg.device)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        print(f"[INFO]: policy loaded through rsl-rl (checkpoint format: {fmt})")
        return policy, {"source": "rsl-rl", "checkpoint_format": fmt}
    except (CheckpointFormatError, KeyError, RuntimeError) as e:
        onnx_path = os.path.splitext(resume_path)[0] + ".onnx"
        print(f"[WARNING]: rsl-rl could not load {resume_path}: {type(e).__name__}: {e}")
        if not os.path.isfile(onnx_path):
            raise
        print(f"[INFO]: falling back to the sibling ONNX export: {onnx_path}")
        return _load_onnx_policy(onnx_path, env.unwrapped.device), {
            "source": "onnx (fallback)",
            "fallback_reason": f"{type(e).__name__}: {e}",
        }


def _run_contract_check(env_cfg, agent_cfg, env, output_path: str | None) -> dict:
    """Compare the live stack against the reference run's dumped config, before any numbers."""
    reference_dir = Path(args_cli.contract_reference)
    if reference_dir.name == "params":
        reference_dir = reference_dir.parent
    reference = contract_check.load_reference(reference_dir)
    live = contract_check.live_contract(env_cfg, agent_cfg, env=env)
    rows = contract_check.compare(reference, live)
    verdict = contract_check.verdict(rows)
    table = contract_check.format_table(rows)
    print(f"[CONTRACT] reference: {reference_dir}\n{table}\n[CONTRACT] verdict: {verdict}")
    mismatches = contract_check.mismatch_summary(rows)
    for line in mismatches:
        print(f"[CONTRACT] MISMATCH {line}")
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            f.write(f"reference: {reference_dir}\nverdict: {verdict}\n\n{table}\n")
            if mismatches:
                f.write("\nMISMATCHES\n" + "\n".join(mismatches) + "\n")
        print(f"[INFO] Wrote contract check to: {output_path}")
    return {"verdict": verdict, "reference": str(reference_dir), "rows": rows, "mismatches": mismatches}

# now that policy.locomotion has registered every platform's gym tasks, resolve
# --platform/--terrain to a concrete task id (unless --task was passed explicitly)
args_cli.task = resolve_task_id(args_cli, play=True)
if jeplo_push.is_jeplo_task_id(args_cli.task):
    # Plugin tasks are registered by env/register.py (not by policy.locomotion); resolve the
    # short Play alias to the registered id before the JEPLO branch registers them.
    args_cli.task = jeplo_push.resolve_jeplo_task_id(args_cli.task)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    platform = get_platform(args_cli.platform)
    magnitudes = [float(m) for m in args_cli.magnitudes.split(",")]
    trials = args_cli.trials_per_cell
    terrain_levels_list = [int(x) for x in args_cli.terrain_levels.split(",")] if args_cli.terrain_levels else None

    # grid cells in (magnitude, terrain_level) order, each repeated `trials` times --
    # env i's cell is cells[i // trials]. terrain_level is None for a Flat (magnitude-only) sweep.
    if terrain_levels_list is None:
        cells = [(m, None) for m in magnitudes]
    else:
        cells = [(m, lvl) for m in magnitudes for lvl in terrain_levels_list]
    num_envs = len(cells) * trials

    magnitudes_tensor = torch.tensor([m for m, _ in cells], device=args_cli.device or "cuda:0").repeat_interleave(
        trials
    )

    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = args_cli.push_time_s + args_cli.window_s + 1.0
    # --arm-payload LO HI: the same payload model the policy may have been trained with, so "with and
    # without the arm" is one flag apart on an otherwise identical sweep (a degenerate range = fixed mass).
    if add_arm_payload_from_args(env_cfg, args_cli):
        print(f"[INFO]: arm payload on the base: {args_cli.arm_payload[0]}-{args_cli.arm_payload[1]} kg")

    env_cfg.events.push_recovery_probe = EventTerm(
        func=apply_single_push,
        mode="interval",
        interval_range_s=(args_cli.push_time_s, args_cli.push_time_s),
        params={
            "magnitudes": magnitudes_tensor,
            "impulse_duration_s": IMPULSE_DURATION_S,
            "asset_cfg": SceneEntityCfg("robot", body_names=platform.root_body_name),
            "log_angles": True,
        },
    )
    # Fires every env.step() (degenerate step_dt interval) to zero out the probe push
    # once IMPULSE_DURATION_S has elapsed -- see push_impulse_event.py.
    step_dt = env_cfg.sim.dt * env_cfg.decimation
    env_cfg.events.push_recovery_probe_clear = EventTerm(
        func=clear_expired_push_impulses,
        mode="interval",
        interval_range_s=(step_dt, step_dt),
        params={"asset_cfg": SceneEntityCfg("robot", body_names=platform.root_body_name)},
    )

    log_root_path = checkpoints_root(os.path.dirname(os.path.dirname(__file__)), agent_cfg)
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)

    # per-env sub-terrain type name, for per-trial CSV logging -- "flat" for a Flat
    # (magnitude-only) sweep, where there's no terrain-type axis at all.
    type_name_per_env = ["flat"] * num_envs

    if terrain_levels_list is not None:
        terrain = env.unwrapped.scene.terrain
        if terrain is None or terrain.terrain_origins is None:
            raise RuntimeError(
                f"--terrain_levels was given but task '{args_cli.task}' has no terrain-difficulty grid "
                "(no TerrainImporter.terrain_origins) -- pass a Rough task instead."
            )
        num_cols = terrain.terrain_origins.shape[1]
        # pin each env's difficulty row directly, bypassing the adaptive placement --
        # spread across terrain_type columns round-robin for variety within a level, same as
        # TerrainImporter's own initial placement does.
        levels_per_env = [lvl for _, lvl in cells for _ in range(trials)]
        types_per_env = [i % num_cols for i in range(num_envs)]
        pin_terrain(env, levels_per_env, types_per_env)

        terrain_generator = env_cfg.scene.terrain.terrain_generator
        type_name_per_env = [
            sub_terrain_type_for_column(terrain_generator, col, num_cols) for col in types_per_env
        ]

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Contract check first: it must be reported BEFORE eval numbers, so a stack move cannot quietly
    # turn "94% -> 61%" into a robustness finding when it is really an observation/action change.
    if args_cli.contract_reference:
        if args_cli.contract_report:
            contract_report_path = args_cli.contract_report
        elif args_cli.output:
            contract_report_path = os.path.splitext(args_cli.output)[0] + "_contract.txt"
        else:
            results_dir = os.path.join(os.path.dirname(__file__), "results")
            os.makedirs(results_dir, exist_ok=True)
            contract_report_path = os.path.join(
                results_dir, f"contract_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')}.txt"
            )
        contract = _run_contract_check(env_cfg, agent_cfg, env, contract_report_path)
        if contract["verdict"] == "CONTRACT MISMATCH" and not args_cli.allow_contract_mismatch:
            raise SystemExit(
                "[CONTRACT] mismatch against the reference run; refusing to produce numbers that are not "
                "comparable. Re-run with --allow_contract_mismatch only if the mismatch itself is the thing "
                "being measured."
            )
    else:
        contract = None

    policy, policy_info = _load_policy(env, agent_cfg, resume_path)
    print(f"[INFO]: policy source: {policy_info}")

    raw_env = env.unwrapped
    asset = raw_env.scene["robot"]
    dt = raw_env.step_dt
    device = raw_env.device

    push_step = round(args_cli.push_time_s / dt)
    window_end_step = round((args_cli.push_time_s + args_cli.window_s) / dt)
    sustain_start_step = round((args_cli.push_time_s + args_cli.window_s - args_cli.sustain_s) / dt)
    total_steps = round(env_cfg.episode_length_s / dt)

    fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
    finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
    roll_pitch_ok_at_end = torch.zeros(num_envs, dtype=torch.bool, device=device)
    tracking_ok_sustained = torch.ones(num_envs, dtype=torch.bool, device=device)
    roll_pitch_bound_rad = math.radians(args_cli.roll_pitch_bound_deg)

    # continuous values, not just pass/fail -- kept alongside the booleans so
    # per-trial results can show *how* a trial failed/passed, not just that it did
    roll_final = torch.zeros(num_envs, device=device)
    pitch_final = torch.zeros(num_envs, device=device)
    tracking_error_max_in_sustain = torch.zeros(num_envs, device=device)

    # Command floor -- a trial's episode (7s, see episode_length_s above) is shorter
    # than the velocity command's own resampling_time_range (10s, both training's
    # and this eval's), so each trial gets exactly ONE sampled command for its whole
    # episode. The standard Uniform(-1,1) distribution (plus its explicit 2%
    # "standing" envs) can hand a trial a near-zero/zero command, which then
    # trivially "recovers" without ever attempting real motion -- eval is a
    # one-shot pass/fail grade (unlike training's continuous distance-based
    # curriculum, which just wastes a low-signal episode rather than mis-grading
    # one), so this is a genuine measurement bug here, not a design choice worth
    # preserving the way it is for training's command distribution. Fixed by
    # flooring the sampled command's xy magnitude, direction preserved when
    # defined (a real low-but-nonzero sample), else a fixed random direction
    # (a "standing" env) chosen once and held for the whole trial -- not
    # re-randomized each step, so the commanded direction doesn't visibly spin
    # in showcase-style video review. See REFERENCES.md.
    # `get_term` (returning the live UniformVelocityCommand instance, not just its
    # cfg) and `vel_command_b` (its (num_envs, 3) xy/yaw command buffer) follow
    # Isaac Lab's stateful-manager convention (CommandManager is a ManagerBase
    # subclass; get_command(name) -- already used elsewhere in this file to READ
    # the current command -- almost certainly delegates to the same term object).
    # Not independently verified against source this session (Isaac Lab isn't
    # installed locally) -- needs a pod-side smoke test to confirm before trusting
    # results from a run that used this flag.
    command_term = raw_env.command_manager.get_term("base_velocity")
    obs = env.get_observations()
    sampled_command_xy = command_term.vel_command_b[:, :2].clone()
    sampled_speed = torch.norm(sampled_command_xy, dim=1)
    random_direction = torch.nn.functional.normalize(torch.randn(num_envs, 2, device=device), dim=1)
    forced_direction = torch.where(
        (sampled_speed > 1e-6).unsqueeze(1),
        sampled_command_xy / sampled_speed.clamp(min=1e-6).unsqueeze(1),
        random_direction,
    )
    min_speed = args_cli.min_command_speed_mps

    def apply_command_floor() -> None:
        if min_speed <= 0.0:
            return
        cmd_xy = command_term.vel_command_b[:, :2]
        too_slow = torch.norm(cmd_xy, dim=1) < min_speed
        cmd_xy[too_slow] = forced_direction[too_slow] * min_speed

    apply_command_floor()
    obs = env.get_observations()  # refresh so the first action already sees the floored command

    # Planar displacement-from-spawn tracking -- added to check a real reliability
    # concern (see REFERENCES.md / RUN_001.md): every "pyramid"-style sub-terrain
    # function (stairs, inverted stairs, boxes, both slope types) reserves a flat
    # platform_width-sized flat zone at the spawn origin by design (confirmed from
    # Isaac Lab v2.3.2's mesh_terrains.py/hf_terrains.py source), so a trial that
    # samples a slow/near-zero velocity command can spend its whole ~7s episode
    # never leaving that flat zone -- meaning its pass/fail result doesn't actually
    # test terrain traversal at all. The command floor above fixes the root cause;
    # this logging measures the remaining effect directly (e.g. a real command that
    # still can't escape a "sticky" terrain type like pyramid_stairs_inv -- see
    # RUN_001.md's dynamics-asymmetry discussion) instead of arguing from geometry.
    initial_pos_xy = as_tensor(asset.data.root_pos_w)[:, :2].clone()
    commanded_speed_mps = torch.norm(command_term.vel_command_b[:, :2], dim=1)
    max_displacement_m = torch.zeros(num_envs, device=device)
    displacement_at_push_m = torch.zeros(num_envs, device=device)
    displacement_at_window_end_m = torch.zeros(num_envs, device=device)

    with torch.inference_mode():
        for step in range(total_steps):
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            apply_command_floor()  # guard against any per-step internal re-zeroing (e.g. standing envs)

            current_disp = torch.norm(as_tensor(asset.data.root_pos_w)[:, :2] - initial_pos_xy, dim=1)
            max_displacement_m = torch.maximum(max_displacement_m, current_disp)
            if step == push_step:
                displacement_at_push_m = current_disp.clone()
            if step == window_end_step:
                displacement_at_window_end_m = current_disp.clone()

            # dones fires for BOTH an actual fall (terminated) and the episode's own
            # natural time_out -- and every trial's episode is deliberately just long
            # enough to time out right after the observation window regardless of
            # outcome (episode_length_s = push_time_s + window_s + 1.0), so treating
            # any `dones` as "fell" incorrectly flags every trial, including clean
            # recoveries, once their episode reaches that time_out. RslRlVecEnvWrapper
            # exposes the split via extras["time_outs"] (dones = terminated | truncated,
            # extras["time_outs"] = truncated) -- only count the non-timeout case as a fall.
            newly_fell = dones.bool() & ~extras["time_outs"].bool() & ~finished
            fell |= newly_fell
            finished |= dones.bool()

            if step >= sustain_start_step and step < window_end_step:
                command = raw_env.command_manager.get_command("base_velocity")
                actual_xy = as_tensor(asset.data.root_lin_vel_b)[:, :2]
                error_xy = torch.norm(command[:, :2] - actual_xy, dim=1)
                tracking_error_max_in_sustain = torch.maximum(tracking_error_max_in_sustain, error_xy)
                tracking_ok_sustained &= (error_xy < args_cli.tracking_error_threshold) | finished

            if step == window_end_step:
                # euler_xyz_from_quat and asset.data.root_quat_w share the stack's native convention (wxyz on Lab 2.3.2,
                # xyzw on Lab 3.0 -- verified: isaaclab/utils/math.py @ v3.0.0-EA documents quat as (x, y, z, w)), so no
                # conversion is needed; as_tensor unwraps the 3.0 ProxyArray.
                roll, pitch, _ = euler_xyz_from_quat(as_tensor(asset.data.root_quat_w))
                roll_final, pitch_final = roll, pitch
                roll_pitch_ok_at_end = (roll.abs() < roll_pitch_bound_rad) & (pitch.abs() < roll_pitch_bound_rad)

    recovered = ~fell & roll_pitch_ok_at_end & tracking_ok_sustained

    # move everything to cpu once, up front -- avoids a device round-trip per field per trial
    fell_cpu = fell.cpu()
    roll_pitch_ok_cpu = roll_pitch_ok_at_end.cpu()
    tracking_ok_cpu = tracking_ok_sustained.cpu()
    recovered_cpu = recovered.cpu()
    roll_final_cpu = roll_final.cpu()
    pitch_final_cpu = pitch_final.cpu()
    tracking_error_max_cpu = tracking_error_max_in_sustain.cpu()
    # written by apply_single_push directly onto raw_env (not via EventTermCfg params --
    # see push_recovery_event.py's docstring for why that doesn't work)
    angle_log_cpu = raw_env.push_angle_log.cpu()
    commanded_speed_cpu = commanded_speed_mps.cpu()
    displacement_at_push_cpu = displacement_at_push_m.cpu()
    displacement_at_window_end_cpu = displacement_at_window_end_m.cpu()
    max_displacement_cpu = max_displacement_m.cpu()

    # cells were laid out as contiguous `trials`-sized blocks, in `cells` order -- cell c's
    # envs are [c * trials, (c + 1) * trials)
    summary_results = []
    trial_results = []
    for c, (mag, lvl) in enumerate(cells):
        lo, hi = c * trials, (c + 1) * trials
        block = recovered_cpu[lo:hi]
        n = int(block.numel())
        successes = int(block.sum())
        terrain_label = lvl if lvl is not None else "flat"
        summary_results.append(
            {
                "magnitude_n": mag,
                "terrain_level": terrain_label,
                "trials": n,
                "successes": successes,
                "success_rate": successes / n,
            }
        )
        print(f"[RESULT] magnitude={mag}N terrain_level={terrain_label}  {successes}/{n} recovered  ({successes / n:.1%})")

        for trial_idx, env_idx in enumerate(range(lo, hi)):
            trial_results.append(
                {
                    "magnitude_n": mag,
                    "terrain_level": terrain_label,
                    "sub_terrain_type": type_name_per_env[env_idx],
                    "trial_index": trial_idx,
                    "push_angle_rad": float(angle_log_cpu[env_idx]),
                    "fell": bool(fell_cpu[env_idx]),
                    "roll_final_rad": float(roll_final_cpu[env_idx]),
                    "pitch_final_rad": float(pitch_final_cpu[env_idx]),
                    "roll_pitch_ok_at_end": bool(roll_pitch_ok_cpu[env_idx]),
                    "tracking_error_max_in_sustain": float(tracking_error_max_cpu[env_idx]),
                    "tracking_ok_sustained": bool(tracking_ok_cpu[env_idx]),
                    "recovered": bool(recovered_cpu[env_idx]),
                    "commanded_speed_mps": float(commanded_speed_cpu[env_idx]),
                    "displacement_at_push_m": float(displacement_at_push_cpu[env_idx]),
                    "displacement_at_window_end_m": float(displacement_at_window_end_cpu[env_idx]),
                    "max_displacement_m": float(max_displacement_cpu[env_idx]),
                }
            )

    output_path = args_cli.output
    if output_path is None:
        results_dir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(results_dir, exist_ok=True)
        output_path = os.path.join(results_dir, f"push_recovery_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')}.csv")
    trials_output_path = output_path.rsplit(".", 1)[0] + "_trials.csv"

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["magnitude_n", "terrain_level", "trials", "successes", "success_rate"])
        writer.writeheader()
        writer.writerows(summary_results)
    print(f"[INFO] Wrote summary results to: {output_path}")

    with open(trials_output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "magnitude_n",
                "terrain_level",
                "sub_terrain_type",
                "trial_index",
                "push_angle_rad",
                "fell",
                "roll_final_rad",
                "pitch_final_rad",
                "roll_pitch_ok_at_end",
                "tracking_error_max_in_sustain",
                "tracking_ok_sustained",
                "recovered",
                "commanded_speed_mps",
                "displacement_at_push_m",
                "displacement_at_window_end_m",
                "max_displacement_m",
            ],
        )
        writer.writeheader()
        writer.writerows(trial_results)
    print(f"[INFO] Wrote per-trial results to: {trials_output_path}")

    # Provenance for the report: which policy source produced these numbers, and whether the contract
    # check against the reference run passed. Without this, a CSV cannot be attributed to a stack.
    eval_info = {
        "task": args_cli.task,
        "policy_source": policy_info,
        "command_floor_mps": args_cli.min_command_speed_mps,
        "magnitudes": args_cli.magnitudes,
        "terrain_levels": args_cli.terrain_levels,
        "trials_per_cell": trials,
        "push_time_s": args_cli.push_time_s,
        "window_s": args_cli.window_s,
        "contract_verdict": (contract or {}).get("verdict"),
        "contract_reference": (contract or {}).get("reference"),
        "contract_mismatches": (contract or {}).get("mismatches", []),
        "summary_csv": output_path,
        "trials_csv": trials_output_path,
    }
    info_path = output_path.rsplit(".", 1)[0] + "_evalinfo.json"
    with open(info_path, "w") as f:
        json.dump(eval_info, f, indent=2)
    print(f"[INFO] Wrote eval provenance to: {info_path}")

    env.close()



def _run_jeplo(args_cli: argparse.Namespace) -> None:
    """Push-recovery sweep for the JEPLO Lab 3.0 plugin env/CTS checkpoints (v1 or v2).

    Reuses the standard judge/thresholds/CSV schema; replaces the ManagerBased scaffolding
    (hydra + rsl-rl runner + command_manager + EventTerm pushes) with the plugin DirectRLEnv,
    the CTS/JEPA checkpoint loader from eval_jeplo_lab3, fixed sampled commands, and manual
    apply_single_push/clear calls.
    """
    import csv
    import json
    from datetime import datetime, timezone

    import gymnasium as gym
    import torch
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import euler_xyz_from_quat
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_env_cfg
    from common.cerberus_compat.isaac_data import as_tensor
    from policy.locomotion.core.terrain_pinning import pin_terrain, sub_terrain_type_for_column
    from policy.locomotion.eval.push_recovery_event import apply_single_push
    from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout, jeplo_v1_layout
    from policy.locomotion.plugins.jeplo_lab3.env import register as jeplo_env_register
    from policy.locomotion.plugins.jeplo_lab3.rl.eval import eval_jeplo_lab3 as jeplo_eval

    if hasattr(jeplo_env_register, "register_all"):
        jeplo_env_register.register_all()

    spec = jeplo_push.jeplo_task_spec(args_cli.task)
    task_id = spec["task_id"]
    magnitudes = [float(m) for m in args_cli.magnitudes.split(",")]
    trials = int(args_cli.trials_per_cell)
    terrain_levels_list = (
        [int(x) for x in args_cli.terrain_levels.split(",")] if args_cli.terrain_levels else None
    )
    cells = jeplo_push.build_grid(magnitudes, terrain_levels_list, trials)
    num_envs = len(cells) * trials

    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = args_cli.push_time_s + args_cli.window_s + 1.0
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    layout = jeplo_v1_layout() if spec["layout_mode"] == "v1" else arm_aware_layout()
    cfg = jeplo_eval._CONFIG.load_config()
    cfg["observation"]["arm_aware"] = bool(spec["arm_aware"])
    device = str(args_cli.device or getattr(env_cfg.sim, "device", "cuda:0"))
    if "cuda" in device and not torch.cuda.is_available():
        print(f"[WARNING] requested device {device} but CUDA is unavailable; using cpu")
        device = "cpu"

    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    type_name_per_env = ["flat"] * num_envs
    if terrain_levels_list is not None:
        terrain = raw_env.scene.terrain
        if terrain is None or getattr(terrain, "terrain_origins", None) is None:
            raise RuntimeError(
                f"--terrain_levels was given but task '{task_id}' has no terrain-difficulty grid"
            )
        num_cols = terrain.terrain_origins.shape[1]
        levels_per_env = [lvl for _, lvl in cells for _ in range(trials)]
        types_per_env = [i % num_cols for i in range(num_envs)]
        pin_terrain(env, levels_per_env, types_per_env)
        # Keep the plugin env's own column map in sync with the pinned terrain_types.
        if hasattr(raw_env, "_env_terrain_cols"):
            raw_env._env_terrain_cols[:] = torch.tensor(
                types_per_env, device=raw_env.device, dtype=torch.long
            )
        terrain_generator = env_cfg.scene.terrain.terrain_generator
        type_name_per_env = [
            sub_terrain_type_for_column(terrain_generator, col, num_cols) for col in types_per_env
        ]
    magnitudes_tensor = torch.tensor(
        [m for m, _ in cells], device=getattr(raw_env, "device", device)
    ).repeat_interleave(trials)

    # Pin the trial command for the whole episode: disable the plugin env's internal command
    # resampling and waypoint goal overwrite (masked direct vs waypoint terrains).
    if hasattr(raw_env, "_cmd_resample_intervals"):
        raw_env._cmd_resample_intervals.fill_(1.0e9)
    if hasattr(raw_env, "_cmd_resample_accums"):
        raw_env._cmd_resample_accums.zero_()
    for mask_name, mask_val in (
        ("_waypoint_command_terrain_mask", False),
        ("_direct_command_terrain_mask", True),
        ("_non_flat_terrain_mask", False),
        ("_flat_terrain_mask", True),
    ):
        if hasattr(raw_env, mask_name):
            getattr(raw_env, mask_name)[:] = mask_val

    env = RslRlVecEnvWrapper(env, clip_actions=None)
    obs = env.get_observations()
    policy, estimator, update_interval = jeplo_eval._load_jepo_policy(
        args_cli.checkpoint, layout, cfg, device
    )
    inference = jeplo_eval._JepoInferencePolicy(policy, estimator, update_interval, device)

    command_np = jeplo_push.sample_push_recovery_commands(
        num_envs, seed=42, min_speed=float(args_cli.min_command_speed_mps)
    )
    commands = torch.as_tensor(command_np, device=raw_env.device, dtype=torch.float32)
    jeplo_eval._apply_fixed_commands(raw_env, commands)
    obs = jeplo_eval._patch_obs_commands(obs, commands, layout, raw_env.device)

    raw_env_device = raw_env.device
    asset = raw_env.scene["robot"] if hasattr(raw_env, "scene") else raw_env._robot
    dt = raw_env.step_dt
    push_step = round(args_cli.push_time_s / dt)
    window_end_step = round((args_cli.push_time_s + args_cli.window_s) / dt)
    sustain_start_step = round((args_cli.push_time_s + args_cli.window_s - args_cli.sustain_s) / dt)
    total_steps = round(env_cfg.episode_length_s / dt)

    fell = torch.zeros(num_envs, dtype=torch.bool, device=raw_env_device)
    finished = torch.zeros(num_envs, dtype=torch.bool, device=raw_env_device)
    roll_pitch_ok_at_end = torch.zeros(num_envs, dtype=torch.bool, device=raw_env_device)
    tracking_ok_sustained = torch.ones(num_envs, dtype=torch.bool, device=raw_env_device)
    roll_pitch_bound_rad = math.radians(args_cli.roll_pitch_bound_deg)
    roll_final = torch.zeros(num_envs, device=raw_env_device)
    pitch_final = torch.zeros(num_envs, device=raw_env_device)
    tracking_error_max_in_sustain = torch.zeros(num_envs, device=raw_env_device)

    env_ids = torch.arange(num_envs, device=raw_env_device)
    asset_cfg = SceneEntityCfg("robot", body_names=jeplo_push.JEPLO_ROOT_BODY_NAME)
    asset_cfg.resolve(raw_env.scene)
    asset_cfg.finalize(raw_env_device)

    with torch.inference_mode():
        for step in range(total_steps):
            jeplo_eval._apply_fixed_commands(raw_env, commands)
            if step == push_step:
                apply_single_push(
                    raw_env,
                    env_ids,
                    magnitudes_tensor,
                    IMPULSE_DURATION_S,
                    asset_cfg,
                    log_angles=True,
                )
            clear_expired_push_impulses(raw_env, env_ids, asset_cfg)
            actions = inference(obs)
            obs, _, dones, extras = env.step(actions)
            time_outs = extras.get("time_outs") if isinstance(extras, dict) or hasattr(extras, "get") else None
            if time_outs is None:
                time_outs = torch.zeros_like(dones, dtype=torch.bool)
            newly_fell = dones.bool() & ~time_outs.bool() & ~finished
            fell |= newly_fell
            finished |= dones.bool()
            inference.reset_dones(dones)

            if sustain_start_step <= step < window_end_step:
                actual_xy = as_tensor(asset.data.root_lin_vel_b)[:, :2]
                error_xy = torch.norm(commands[:, :2] - actual_xy, dim=1)
                tracking_error_max_in_sustain = torch.maximum(tracking_error_max_in_sustain, error_xy)
                tracking_ok_sustained &= (error_xy < args_cli.tracking_error_threshold) | finished

            if step == window_end_step:
                roll, pitch, _ = euler_xyz_from_quat(as_tensor(asset.data.root_quat_w))
                roll_final, pitch_final = roll, pitch
                roll_pitch_ok_at_end = (roll.abs() < roll_pitch_bound_rad) & (
                    pitch.abs() < roll_pitch_bound_rad
                )

    recovered = ~fell & roll_pitch_ok_at_end & tracking_ok_sustained
    fell_cpu = fell.cpu()
    roll_pitch_ok_cpu = roll_pitch_ok_at_end.cpu()
    tracking_ok_cpu = tracking_ok_sustained.cpu()
    recovered_cpu = recovered.cpu()
    roll_final_cpu = roll_final.cpu()
    pitch_final_cpu = pitch_final.cpu()
    tracking_error_max_cpu = tracking_error_max_in_sustain.cpu()
    angle_log_cpu = raw_env.push_angle_log.cpu()
    commanded_speed_cpu = torch.norm(commands[:, :2], dim=1).cpu()
    displacement_at_push_cpu = torch.zeros(num_envs)
    displacement_at_window_end_cpu = torch.zeros(num_envs)
    max_displacement_cpu = torch.zeros(num_envs)

    summary_results = jeplo_push.summarize_cells(cells, trials, recovered_cpu.tolist())
    trial_results = []
    for c, (mag, lvl) in enumerate(cells):
        lo, hi = c * trials, (c + 1) * trials
        row = summary_results[c]
        terrain_label = row["terrain_level"]
        print(
            f"[RESULT] magnitude={mag}N terrain_level={terrain_label}  "
            f"{row['successes']}/{row['trials']} recovered  ({row['success_rate']:.1%})"
        )
        for trial_idx, env_idx in enumerate(range(lo, hi)):
            trial_results.append(
                {
                    "magnitude_n": mag,
                    "terrain_level": terrain_label,
                    "sub_terrain_type": type_name_per_env[env_idx],
                    "trial_index": trial_idx,
                    "push_angle_rad": float(angle_log_cpu[env_idx]),
                    "fell": bool(fell_cpu[env_idx]),
                    "roll_final_rad": float(roll_final_cpu[env_idx]),
                    "pitch_final_rad": float(pitch_final_cpu[env_idx]),
                    "roll_pitch_ok_at_end": bool(roll_pitch_ok_cpu[env_idx]),
                    "tracking_error_max_in_sustain": float(tracking_error_max_cpu[env_idx]),
                    "tracking_ok_sustained": bool(tracking_ok_cpu[env_idx]),
                    "recovered": bool(recovered_cpu[env_idx]),
                    "commanded_speed_mps": float(commanded_speed_cpu[env_idx]),
                    "displacement_at_push_m": float(displacement_at_push_cpu[env_idx]),
                    "displacement_at_window_end_m": float(displacement_at_window_end_cpu[env_idx]),
                    "max_displacement_m": float(max_displacement_cpu[env_idx]),
                }
            )

    output_path = args_cli.output
    if output_path is None:
        results_dir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(results_dir, exist_ok=True)
        output_path = os.path.join(
            results_dir, f"push_recovery_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')}.csv"
        )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    trials_output_path = output_path.rsplit(".", 1)[0] + "_trials.csv"
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["magnitude_n", "terrain_level", "trials", "successes", "success_rate"]
        )
        writer.writeheader()
        writer.writerows(summary_results)
    print(f"[INFO] Wrote summary results to: {output_path}")
    with open(trials_output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "magnitude_n",
                "terrain_level",
                "sub_terrain_type",
                "trial_index",
                "push_angle_rad",
                "fell",
                "roll_final_rad",
                "pitch_final_rad",
                "roll_pitch_ok_at_end",
                "tracking_error_max_in_sustain",
                "tracking_ok_sustained",
                "recovered",
                "commanded_speed_mps",
                "displacement_at_push_m",
                "displacement_at_window_end_m",
                "max_displacement_m",
            ],
        )
        writer.writeheader()
        writer.writerows(trial_results)
    print(f"[INFO] Wrote per-trial results to: {trials_output_path}")

    eval_info = {
        "task": task_id,
        "policy_source": {
            "source": "jeplo_cts_checkpoint",
            "checkpoint": args_cli.checkpoint,
            "layout": layout.name,
            "jeplo_branch": True,
        },
        "command_floor_mps": args_cli.min_command_speed_mps,
        "command_seed": 42,
        "magnitudes": args_cli.magnitudes,
        "terrain_levels": args_cli.terrain_levels,
        "trials_per_cell": trials,
        "push_time_s": args_cli.push_time_s,
        "window_s": args_cli.window_s,
        "contract_verdict": None,
        "contract_reference": None,
        "contract_mismatches": [],
        "summary_csv": output_path,
        "trials_csv": trials_output_path,
    }
    info_path = output_path.rsplit(".", 1)[0] + "_evalinfo.json"
    with open(info_path, "w") as f:
        json.dump(eval_info, f, indent=2)
    print(f"[INFO] Wrote eval provenance to: {info_path}")
    env.close()


if __name__ == "__main__":
    if jeplo_push.is_jeplo_task_id(args_cli.task):
        _run_jeplo(args_cli)
    else:
        main()
    simulation_app.close()
