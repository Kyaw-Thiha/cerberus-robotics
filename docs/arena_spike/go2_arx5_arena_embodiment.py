#!/usr/bin/env python3
"""Draft: register a FIXED-BASE Go2 + ARX5 (legs stowed) as an Isaac Lab Arena embodiment.

STATUS: NOT RUN. Nothing in this file has been executed against Arena or Isaac Sim. It is a
spike artifact for `docs/arena_mimic_check.md` (Session 17, Track Q), written against Isaac Lab
Arena ``release/0.4.0`` (commit ``880f5c1``, 2026-11-30) and Isaac Lab ``v3.0.0``
(``e3f7d9ff``). Only the pure-Python part is verified locally:

    python docs/arena_spike/go2_arx5_arena_embodiment.py --self-check

which checks that every joint this draft touches is addressed by name and that the name -> index
mapping is correct against the fused body's real runtime joint order (four hips, four thighs,
``joint1``, four calves, ``joint2``..``joint6``, then the two fingers -- ``docs/showcase.md:216``).
It does not import Isaac Sim, Isaac Lab or Arena unless ``build()`` is called.

Why this file exists when ``common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`` already
does: that module is the one that ran (W2a, 2026-10-05, on Arena main @ ``34bb35a85``/EA). This
draft is the same shape reduced to the minimum Arena 0.4.0 requires, with the four differences
that the compatibility check found (see `docs/arena_mimic_check.md`, Q3):

1. legs are parked by an actuator target set in the reset event and never appear in the action
   space (Arena's Franka template has no leg concept; a leg action term would change the action
   dimension Mimic records);
2. the joint order is resolved by name at build time and asserted, instead of being assumed;
3. the Mimic env implements the Lab 3.0 ``action_noise_dict`` signature (Arena's own copied
   Franka Mimic env still uses the deprecated ``noise`` argument);
4. ``registry_name`` is set explicitly (Arena asserts it is not None in ``EmbodimentBase.__init__``).

Everything marked ``# UNVERIFIED`` has not been run on a GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Pure-Python contract only: no isaaclab/arena import at module level.
from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_JOINT_LIMITS_RAD,
    ARX5_STOWED_JOINT_POS,
    GO2_LEG_JOINTS,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN_M,
)

REGISTRY_NAME = "go2_arx5_fixed_base"
"""Arena asset-registry key. Must be unique among embodiments (Arena's AssetRegistry raises on dupes)."""

ROBOT_PRIM_PATH = "{ENV_REGEX_NS}/Robot"
ROBOT_BASE_PRIM = "{ENV_REGEX_NS}/Robot/base"
EE_TARGET_PRIM = "{ENV_REGEX_NS}/Robot/base/base_link/link1/link2/link3/link4/link5/link6/eef_link"
"""TCP prim of the URDF-converted fused USD (`GO2_ARX5_TCP_PRIM_REL_PATH` in go2_arx5_spec)."""

EE_FRAME_NAME = "ee_frame"
COMMAND_BODY_NAME = "eef_link"

RUNTIME_JOINT_ORDER = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "joint1",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "joint8",
)
"""The fused USD's runtime joint order, as measured (docs/showcase.md:216).

The arm's `joint1` sits between the thighs and the calves. Any code that assumes "12 legs, then
joint1..6" reads `RL_calf_joint` as `joint1`; that mistake is what session 9's stow checker made.
The draft therefore never indexes by position -- it maps names, and asserts the mapping below.
"""

STOWED_LEG_TARGET = 0.0
"""Radian target for every leg joint while parked. Matches the fused USD's default leg pose.

UNVERIFIED: whether 0.0 is the pose the fused USD actually settles to when spawned. W2a/W1.5a
measured the *arm* holding to 0.042 rad and the legs sagging 0.58 rad under PD hold at stock
gains, so the legs will sag here too -- the fixed base carries them, so only the visual pose moves.
"""


def resolve_joint_indices(runtime_joint_names: Sequence[str], wanted: Iterable[str]) -> dict[str, int]:
    """Map wanted joint names to indices in ``runtime_joint_names``, by name only.

    Raises ``ValueError`` if a wanted joint is absent, or if the runtime list repeats a name (which
    would make the answer ambiguous). Never accepts an index as input.
    """
    if len(set(runtime_joint_names)) != len(runtime_joint_names):
        dupes = sorted({n for n in runtime_joint_names if list(runtime_joint_names).count(n) > 1})
        raise ValueError(f"runtime joint names are not unique: {dupes}")
    index = {name: i for i, name in enumerate(runtime_joint_names)}
    missing = [name for name in wanted if name not in index]
    if missing:
        raise ValueError(f"joints not present in the articulation: {missing}")
    return {name: index[name] for name in wanted}


def stowed_joint_targets() -> dict[str, float]:
    """Every actuated joint's parked target, keyed by name: legs 0, arm at the spec stow, fingers open."""
    targets = {joint: STOWED_LEG_TARGET for joint in GO2_LEG_JOINTS}
    targets.update({joint: ARX5_STOWED_JOINT_POS[joint] for joint in ARX5_ARM_JOINTS})
    targets.update({joint: GRIPPER_OPEN_M for joint in GRIPPER_JOINT_NAMES})
    if set(targets) != set(RUNTIME_JOINT_ORDER):
        raise ValueError(
            "stowed targets and runtime joint order disagree: "
            f"missing {sorted(set(RUNTIME_JOINT_ORDER) - set(targets))}, "
            f"extra {sorted(set(targets) - set(RUNTIME_JOINT_ORDER))}"
        )
    return targets


@dataclass(frozen=True)
class FixedBaseGo2Arx5Spec:
    """The parts of the embodiment that are data, not code. One place to change a dimension."""

    registry_name: str = REGISTRY_NAME
    robot_usd_path: str = ""  # filled by build() from the description package
    fixed_base: bool = True
    disable_gravity: bool = True
    """Relative IK has no gravity feed-forward: with gravity on, the arm sags and every relative
    command re-anchors on the sagged pose (W2a measured 0.974 rad of sag in 60 steps). Correct for a
    fixed base, WRONG for a legged one -- this is the reason the embodiment is fixed-base only."""
    arm_joint_names: tuple[str, ...] = field(default_factory=lambda: tuple(ARX5_ARM_JOINTS))
    gripper_joint_names: tuple[str, ...] = field(default_factory=lambda: tuple(GRIPPER_JOINT_NAMES))
    stuck_leg_joints: tuple[str, ...] = field(default_factory=lambda: tuple(GO2_LEG_JOINTS))
    ee_frame_name: str = EE_FRAME_NAME
    command_body_name: str = COMMAND_BODY_NAME
    ik_method: str = "dls"
    ik_command_type: str = "pose"
    ik_use_relative_mode: bool = True
    ik_scale: float = 1.0
    gripper_open_m: float = GRIPPER_OPEN_M
    gripper_close_m: float = 0.0
    arm_joint_limits_rad: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(ARX5_JOINT_LIMITS_RAD)
    )

    def validate(self) -> None:
        """Fail fast on the mistakes that would otherwise show up as a silent mis-indexing."""
        overlap = set(self.arm_joint_names) & set(self.stuck_leg_joints)
        if overlap:
            raise ValueError(f"arm and leg joint sets overlap: {sorted(overlap)}")
        if not self.fixed_base:
            raise ValueError("this draft only supports a fixed base; set fixed_base=True")
        for joint in (*self.arm_joint_names, *self.gripper_joint_names, *self.stuck_leg_joints):
            if joint not in RUNTIME_JOINT_ORDER:
                raise ValueError(f"joint {joint!r} is not in the fused body's runtime joint order")
        if not 0.0 <= self.gripper_close_m < self.gripper_open_m:
            raise ValueError("gripper_close_m must be below gripper_open_m")

    def action_dim(self) -> int:
        """Mimic records this dimension: 6 relative-pose deltas + 1 binary gripper. No leg actions."""
        return 6 + 1


def build(spec: FixedBaseGo2Arx5Spec | None = None):
    """Define and register the Arena embodiment class. Needs the Isaac app; NOT RUN in this session.

    Called from a pod script after ``AppLauncher`` has created the app, for the same reason
    ``common/cerberus_worlds/arena_assets`` imports lazily: Arena pulls in ``pxr``/Kit.
    """
    spec = spec or FixedBaseGo2Arx5Spec()
    spec.validate()

    import isaaclab.sim as sim_utils
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs import mdp
    from isaaclab.envs.mdp.actions.actions_cfg import (
        BinaryJointPositionActionCfg,
        DifferentialInverseKinematicsActionCfg,
    )
    from isaaclab.managers import EventTermCfg, SceneEntityCfg
    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm
    from isaaclab.sensors.frame_transformer.frame_transformer_cfg import (
        FrameTransformerCfg,
    )
    from isaaclab.utils import configclass
    from isaaclab_arena.assets.register import register_asset
    from isaaclab_arena.embodiments.common.arm_mode import ArmMode
    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import (
        IsaacLabArenaManagerBasedRLMimicEnv,
    )
    from isaaclab_tasks.contrib.stack.mdp.observations import (
        ee_frame_pos,
        ee_frame_quat,
    )
    from isaaclab_tasks.contrib.stack.stack_env_cfg import make_ee_frame_cfg

    from common.cerberus_description.go2_arx5_cfg import make_go2_arx5_cfg

    targets = stowed_joint_targets()

    def robot_cfg():
        robot = make_go2_arx5_cfg(fix_base=spec.fixed_base)
        rigid = robot.spawn.rigid_props or sim_utils.RigidBodyPropertiesCfg()
        robot = robot.replace(spawn=robot.spawn.replace(rigid_props=rigid.replace(disable_gravity=spec.disable_gravity)))
        return robot.replace(prim_path=ROBOT_PRIM_PATH)

    def reset_to_stowed(env, env_ids=None, asset_name: str = "robot"):
        """Write the parked pose AND its actuator target, so the PD loop holds it rather than the sim."""
        robot = env.scene[asset_name]
        import torch

        ids = torch.arange(robot.num_instances, device=robot.device) if env_ids is None else env_ids
        names = list(robot.joint_names)
        resolve_joint_indices(names, targets)  # raises if the USD lost a joint
        row = [targets[name] for name in names]
        ordered = torch.tensor([row], device=robot.device, dtype=torch.float32).repeat(len(ids), 1)
        robot.write_joint_position_to_sim_index(position=ordered, joint_ids=None, env_ids=ids)
        robot.set_joint_position_target_index(target=ordered, joint_ids=None, env_ids=ids)

    @configclass
    class Go2Arx5FixedBaseSceneCfg:
        robot = None  # ArticulationCfg, set below
        ee_frame: FrameTransformerCfg = make_ee_frame_cfg(
            base_prim_path=ROBOT_BASE_PRIM,
            target_specs=[(EE_TARGET_PRIM, "end_effector", (0.0, 0.0, 0.0))],
            marker_scale=(0.05, 0.05, 0.05),
        )

    @configclass
    class Go2Arx5FixedBaseActionsCfg:
        arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=list(spec.arm_joint_names),
            body_name=spec.command_body_name,
            controller=DifferentialIKControllerCfg(
                command_type=spec.ik_command_type,
                use_relative_mode=spec.ik_use_relative_mode,
                ik_method=spec.ik_method,
            ),
            scale=spec.ik_scale,
        )
        gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(spec.gripper_joint_names),
            open_command_expr={j: spec.gripper_open_m for j in spec.gripper_joint_names},
            close_command_expr={j: spec.gripper_close_m for j in spec.gripper_joint_names},
        )

    @configclass
    class Go2Arx5FixedBaseObservationsCfg:
        @configclass
        class PolicyCfg(ObsGroup):
            actions = ObsTerm(func=mdp.last_action)
            joint_pos = ObsTerm(func=mdp.joint_pos_rel)
            joint_vel = ObsTerm(func=mdp.joint_vel_rel)
            # UNVERIFIED: ee_frame_pos/quat are the stack task's helpers. They are world-frame minus
            # the env origin; with a fixed base at the env origin that equals the controller frame,
            # which is why the fixed base matters here.
            eef_pos = ObsTerm(func=ee_frame_pos)
            eef_quat = ObsTerm(func=ee_frame_quat)
            gripper_pos = ObsTerm(
                func=mdp.joint_pos,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(spec.gripper_joint_names))},
            )

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

        policy = PolicyCfg()

    class StowedLegsMimicEnv(IsaacLabArenaManagerBasedRLMimicEnv):
        """The five Mimic methods, for a single arm with one binary gripper.

        Deliberately mirrors ``policy/manipulation/go2_arx5_stack/mimic_env.py``, which implements the
        Lab 3.0 signature (``action_noise_dict``); Arena's own Franka copy still takes the deprecated
        ``noise`` float and only works because Lab 3.0 falls back to it.
        """

        def get_robot_eef_pose(self, eef_name, env_ids=None):
            ids = slice(None) if env_ids is None else env_ids
            import isaaclab.utils.math as PoseUtils

            pos = self.obs_buf["policy"]["eef_pos"][ids]
            quat = self.obs_buf["policy"]["eef_quat"][ids]
            return PoseUtils.make_pose(pos, PoseUtils.matrix_from_quat(quat))

        def target_eef_pose_to_action(self, target_eef_pose_dict, gripper_action_dict, action_noise_dict=None, env_id=0):
            import isaaclab.utils.math as PoseUtils
            import torch

            eef_name = next(iter(self.cfg.subtask_configs.keys()))
            (target_pose,) = target_eef_pose_dict.values()
            target_pos, target_rot = PoseUtils.unmake_pose(target_pose)
            curr_pose = self.get_robot_eef_pose(eef_name, env_ids=[env_id])[0]
            curr_pos, curr_rot = PoseUtils.unmake_pose(curr_pose)
            delta_pos = target_pos - curr_pos
            delta_rot = PoseUtils.axis_angle_from_quat(
                PoseUtils.quat_from_matrix(target_rot.matmul(curr_rot.transpose(-1, -2)))
            )
            pose_action = torch.cat([delta_pos, delta_rot], dim=0)
            if action_noise_dict is not None:
                pose_action = pose_action + action_noise_dict[eef_name] * torch.randn_like(pose_action)
                pose_action = torch.clamp(pose_action, -1.0, 1.0)
            (gripper_action,) = gripper_action_dict.values()
            return torch.cat([pose_action, gripper_action], dim=0)

        def action_to_target_eef_pose(self, action):
            import isaaclab.utils.math as PoseUtils
            import torch

            eef_name = next(iter(self.cfg.subtask_configs.keys()))
            curr_pos, curr_rot = PoseUtils.unmake_pose(self.get_robot_eef_pose(eef_name, env_ids=None))
            target_pos = curr_pos + action[:, :3]
            delta_rot = action[:, 3:6]
            angle = torch.linalg.norm(delta_rot, dim=-1, keepdim=True)
            axis = delta_rot / angle.clamp(min=1e-8)
            quat = PoseUtils.quat_from_angle_axis(angle.squeeze(1), axis).squeeze(0)
            return {eef_name: PoseUtils.make_pose(target_pos, torch.matmul(PoseUtils.matrix_from_quat(quat), curr_rot))}

        def actions_to_gripper_actions(self, actions):
            return {next(iter(self.cfg.subtask_configs.keys())): actions[:, -1:]}

        # get_subtask_term_signals: not overridden. The committed module derives grasp_1 from a
        # subtask_terms observation group; an override is optional in Lab 3.0 and only needed for
        # automatic annotation. UNVERIFIED which of the two the spike will need.

    @configclass
    class Go2Arx5FixedBaseEventCfg:
        reset_robot = EventTermCfg(func=reset_to_stowed, mode="reset", params={"asset_name": "robot"})

    @register_asset
    class FixedBaseGo2Arx5Embodiment(EmbodimentBase):
        registry_name = spec.registry_name
        tags = ["embodiment"]
        default_arm_mode = ArmMode.SINGLE_ARM

        def __init__(self, enable_cameras=False, initial_pose=None, arm_mode=None, **kwargs):
            super().__init__(
                enable_cameras=enable_cameras,
                initial_pose=initial_pose,
                concatenate_observation_terms=kwargs.get("concatenate_observation_terms", False),
                arm_mode=arm_mode,
            )
            self.scene_config = Go2Arx5FixedBaseSceneCfg()
            self.scene_config.robot = robot_cfg()
            self.action_config = Go2Arx5FixedBaseActionsCfg()
            self.observation_config = Go2Arx5FixedBaseObservationsCfg()
            self.event_config = Go2Arx5FixedBaseEventCfg()
            self.mimic_env = StowedLegsMimicEnv
            # No camera_config: a policy that needs images must add one; Arena's base class only
            # composes camera observations when enable_cameras=True AND camera_config is set.

        def get_ee_frame_name(self, arm_mode):
            return spec.ee_frame_name

        def get_command_body_name(self):
            return spec.command_body_name

    return FixedBaseGo2Arx5Embodiment


def self_check() -> int:
    """Local, Isaac-free checks. Exit 0 = the name bookkeeping is right."""
    spec = FixedBaseGo2Arx5Spec()
    spec.validate()
    targets = stowed_joint_targets()
    index = resolve_joint_indices(RUNTIME_JOINT_ORDER, targets)
    problems: list[str] = []

    if sorted(index.values()) != list(range(len(RUNTIME_JOINT_ORDER))):
        problems.append("name mapping is not a permutation of the runtime order")
    # The mistake this draft exists to prevent: joint1 must NOT be taken as index 12.
    if index["joint1"] != RUNTIME_JOINT_ORDER.index("joint1"):
        problems.append("joint1 resolved to the wrong index")
    if RUNTIME_JOINT_ORDER[index["joint1"] - 1] != "RR_thigh_joint":
        problems.append("joint1 no longer follows the thighs; the fixture drifted")
    for joint in spec.arm_joint_names:
        if index[joint] < index["joint1"]:
            problems.append(f"{joint} resolved before joint1")
    if spec.action_dim() != 7:
        problems.append("action dimension must be 7 (6 pose deltas + 1 gripper)")
    if spec.disable_gravity is not True:
        problems.append("a fixed-base relative-IK embodiment must not keep gravity on")
    try:
        resolve_joint_indices(RUNTIME_JOINT_ORDER, ["joint9"])
    except ValueError:
        pass
    else:
        problems.append("unknown joints must raise")

    print(
        json.dumps(
            {
                "registry_name": spec.registry_name,
                "runtime_joint_order_len": len(RUNTIME_JOINT_ORDER),
                "action_dim": spec.action_dim(),
                "joint1_index": index["joint1"],
                "indices": index,
                "problems": problems,
            },
            indent=2,
        )
    )
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="run the Isaac-free checks")
    args = parser.parse_args(argv)
    if not args.self_check:
        parser.error("only --self-check is available off-pod; build() needs the Isaac app")
    return self_check()


if __name__ == "__main__":
    raise SystemExit(main())
