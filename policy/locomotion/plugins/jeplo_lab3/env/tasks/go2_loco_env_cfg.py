# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0 (DirectRLEnv scene cfg + PhysX config).
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""JEPLO Go2 parkour env config (Lab 3.0 / GO2_ARX5 port).

UNTESTED IN SIMULATOR.

Key port changes vs JEPLO `tasks/go2_loco_env_cfg.py` (breakage_env.md rows 8-13, 19-26):
- scene entities are declared in ``Go2LocoSceneCfg(InteractiveSceneCfg)`` so Lab 3.0's clone
  lifecycle replicates them (robot, terrain, sensors, light); the old manual creation in
  ``_setup_scene`` and ``scene.clone_environments`` are gone;
- robot is ``GO2_ARX5_CFG`` (from ``common/cerberus_description``) with JEPLO Go2HV leg actuators,
  never a hand-built Go2 URDF; prim path anchors on the fused USD base prim ``Geometry/base``;
- ``SimulationCfg`` uses ``physics=PhysxCfg(...)`` (Lab 3.0) and pins PhysX + legacy actuators via
  ``common.cerberus_compat.physics``;
- ``isaaclab_tasks.manager_based.locomotion.velocity.mdp`` -> ``isaaclab.envs.mdp``;
- Mid360 offset ``rot`` converted wxyz ``(0,1,0,0)`` -> xyzw ``(1,0,0,0)`` (180 deg about x).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from common.cerberus_compat.physics import pin_physx
from common.cerberus_description.go2_arx5_spec import GO2_ARX5_BASE_PRIM_REL_PATH

from ..assets.go2_arx5 import make_go2_arx5_robot_cfg
from ..layout import layout_for_task
from ..sensor.lidar_pattern import RaySphericalSlicePatternCfg
from ..sensor.mid360_raycaster import Mid360RayCaster
from ..tasks.go2_loco_events import (
    randomize_motor_zero_offset as randomize_motor_zero_offset_event,
)
from ..tasks.go2_loco_events import (
    reset_root_state_uniform as reset_root_state_uniform_event,
)
from ..terrain.parkour_terrain_importer import ParkourTerrainImporter
from ..terrain.parkour_terrains_cfg import PARKOUR_TERRAINS_CFG

try:  # Lab 3.0 keeps PhysxCfg in isaaclab_physx
    from isaaclab_physx.physics import PhysxCfg
except Exception:  # noqa: BLE001 # pragma: no cover - fallback for earlier Lab 3.0 EA snapshots
    from isaaclab.sim import PhysxCfg  # type: ignore[attr-defined,no-redef]

BASE_PRIM_PATH = "{ENV_REGEX_NS}/Robot/" + GO2_ARX5_BASE_PRIM_REL_PATH


@configclass
class EventCfg:
    """Configuration for events (Lab 3.0 event terms)."""

    randomize_rigid_body_mass_base = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-2.0, 5.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_mass_others = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base).*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_com_positions = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            # Policy leg joints by name only: the arm stays at its stowed / goal-driven pose.
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "FL_hip_joint",
                    "FR_hip_joint",
                    "RL_hip_joint",
                    "RR_hip_joint",
                    "FL_thigh_joint",
                    "FR_thigh_joint",
                    "RL_thigh_joint",
                    "RR_thigh_joint",
                    "FL_calf_joint",
                    "FR_calf_joint",
                    "RL_calf_joint",
                    "RR_calf_joint",
                ],
                preserve_order=True,
            ),
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    randomize_motor_zero_offset = EventTerm(
        func=randomize_motor_zero_offset_event,
        mode="reset",
        params={"offset_range": (-0.035, 0.035)},
    )
    randomize_push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={
            "velocity_range": {
                "x": (-0.4, 0.4),
                "y": (-0.4, 0.4),
                "roll": (-0.6, 0.6),
                "pitch": (-0.6, 0.6),
                "yaw": (-0.6, 0.6),
            }
        },
    )
    randomize_rigid_body_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.0, 2.0),
            "dynamic_friction_range": (0.0, 2.0),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    reset_base = EventTerm(
        func=reset_root_state_uniform_event,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )


@configclass
class RewardCfg:
    """RobotLab Go2 reward weights and schedules."""

    base_height_target = 0.38
    track_lin_vel_xy_exp = 2.0
    track_ang_vel_z_exp = 1.0
    lin_vel_z_l2_initial = -2.0
    lin_vel_z_l2_final = 0.0
    lin_vel_z_l2_start_iteration = 0
    lin_vel_z_l2_end_iteration = 1500
    ang_vel_xy_l2 = -0.05
    joint_acc_l2 = -1.0e-7
    joint_power = -2.0e-5
    joint_torques_l2 = -1.0e-4
    base_height_l2_initial = -1.0
    base_height_l2_final = -10.0
    base_height_l2_start_iteration = 0
    base_height_l2_end_iteration = 5000
    action_rate_l2 = -0.01
    action_smoothness_l2 = -0.01
    undesired_contacts = -1.0
    undesired_contact_threshold = 5.0
    joint_pos_limits = -2.0
    feet_regulation = -0.05
    hip_pos_penalty_l1 = -0.05
    joint_pos_penalty_l1 = -0.01


@configclass
class Go2LocoSceneCfg(InteractiveSceneCfg):
    """Lab 3.0 scene: terrain, robot, LiDAR/height raycasters, contact sensor, light."""

    terrain: TerrainImporterCfg = TerrainImporterCfg(
        class_type=ParkourTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=PARKOUR_TERRAINS_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=None,
        debug_vis=False,
    )

    robot: ArticulationCfg = make_go2_arx5_robot_cfg("{ENV_REGEX_NS}/Robot")

    # height map raycaster (300 cells = 20 x 15 grid)
    height_scanner: RayCasterCfg = RayCasterCfg(
        prim_path=BASE_PRIM_PATH,
        offset=RayCasterCfg.OffsetCfg(pos=(0.4, 0.0, 10.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(2.0 - 2e-9, 1.5 - 2e-9)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
    )

    # Reward-only local ground-height scanner.
    height_scanner_small: RayCasterCfg = RayCasterCfg(
        prim_path=BASE_PRIM_PATH,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.4, 0.3)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
    )

    # mid360 lidar; offset rot is xyzw in Lab 3.0: (1,0,0,0) = 180 deg about x
    # (JEPLO wxyz literal was (0,1,0,0) = same rotation).
    mid360: RayCasterCfg = RayCasterCfg(
        prim_path=BASE_PRIM_PATH,
        offset=RayCasterCfg.OffsetCfg(pos=(0.275, 0.0, 0.148), rot=(1.0, 0.0, 0.0, 0.0)),
        drift_range=(-0.03, 0.03),
        ray_alignment="base",
        pattern_cfg=RaySphericalSlicePatternCfg(),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        max_distance=2.0,
        class_type=Mid360RayCaster,
    )

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        track_pose=True,
    )

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0),
    )


@configclass
class Go2LocoEnvCfg(DirectRLEnvCfg):
    ui_window_class_type: type | None = None
    episode_length_s = 25.0
    decimation = 4

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=4,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**18, gpu_collision_stack_size=512 * 1024 * 1024),
    )

    state_space = 0

    arm_aware: bool = False
    # Dynamic per-step arm occlusion mask in the depth image (INFERRED geometry). False for the flat
    # stowed reproduction; True for the arm-aware task. Logged in params/env.yaml via dump_yaml.
    arm_occlusion_mask: bool = False
    # Arm control interface variant: "ik" (default, EE pose goals via Lab DLS IK) or
    # "joint_targets" (arm joint targets sampled from the reachable pose set via JointPositionActionCfg).
    arm_interface: str = "ik"
    action_space = 12
    action_scale = 0.25
    action_target_clip = (-100.0, 100.0)
    is_play_env = False

    cmd_resample_interval = (4.0, 4.0)

    scene: Go2LocoSceneCfg = Go2LocoSceneCfg(num_envs=4096, env_spacing=10, replicate_physics=True)
    events: EventCfg = EventCfg()
    rewards: RewardCfg = RewardCfg()

    # lidar spherical depth image
    lidar_num_stacked: int = 10
    lidar_noise_std: float = 0.005
    lidar_bottom_dropout_fraction: float = 0.05

    num_obs_hist = 10
    num_depth_stack = 2
    depth_delay = 1
    depth_update_freq = 5
    obs_proprio_dim = 45
    obs_proprio_hist_dim = obs_proprio_dim * num_obs_hist
    obs_height_scan_dim = 300
    obs_priv_dim = 50
    obs_critic_proprio_dim = obs_proprio_dim

    obs_proprio_hist_range = (0, obs_proprio_hist_dim)
    obs_height_scan_range = (obs_proprio_hist_range[1], obs_proprio_hist_range[1] + obs_height_scan_dim)
    obs_priv_range = (obs_height_scan_range[1], obs_height_scan_range[1] + obs_priv_dim)
    obs_critic_proprio_range = (obs_priv_range[1], obs_priv_range[1] + obs_critic_proprio_dim)
    observation_space = obs_critic_proprio_range[1]

    obs_curr_proprio_range = (obs_proprio_hist_range[0], obs_proprio_hist_range[0] + obs_proprio_dim)
    obs_curr_proprio_actions_range = (obs_curr_proprio_range[0] + 33, obs_curr_proprio_range[0] + 45)
    obs_curr_proprio_feet_contact_range = (
        obs_curr_proprio_actions_range[1],
        obs_curr_proprio_actions_range[1] + 4,
    )
    obs_curr_proprio_terrain_flat_one_hot_range = (
        obs_curr_proprio_feet_contact_range[1],
        obs_curr_proprio_feet_contact_range[1] + 2,
    )
    obs_curr_proprio_cmd_range = (obs_curr_proprio_range[0] + 6, obs_curr_proprio_range[0] + 9)
    obs_base_lin_vel_dim = 3
    obs_base_lin_vel_range = (obs_priv_range[0], obs_priv_range[0] + obs_base_lin_vel_dim)
    obs_foot_clearance_dim = 4
    obs_foot_clearance_range = (obs_base_lin_vel_range[1], obs_base_lin_vel_range[1] + obs_foot_clearance_dim)

    def __post_init__(self):
        # ONE layout source: JEPLO flat v1 (45-D frame) or arm-aware v2 (62-D frame, 17-D arm extras)
        layout = layout_for_task(bool(self.arm_aware), str(self.arm_interface))
        self.obs_proprio_dim = layout.frame_dim
        self.obs_proprio_hist_dim = layout.proprio_history_dim
        self.obs_height_scan_dim = layout.height_scan_dim
        self.obs_priv_dim = layout.privileged.dim
        self.obs_critic_proprio_dim = layout.critic_proprio.dim
        self.observation_space = layout.observation_space
        for attr, span in layout.legacy_ranges().items():
            setattr(self, attr, span)
        self.obs_curr_proprio_range = (0, layout.frame_dim)
        actions = layout.frame.term_slice("prev_actions")
        self.obs_curr_proprio_actions_range = (actions.start, actions.stop)
        self.obs_curr_proprio_feet_contact_range = (actions.stop, actions.stop + 4)
        self.obs_curr_proprio_terrain_flat_one_hot_range = (actions.stop + 4, actions.stop + 6)
        cmd_lin = layout.frame.term_slice("cmd_lin_vel")
        cmd_ang = layout.frame.term_slice("cmd_ang_vel")
        self.obs_curr_proprio_cmd_range = (cmd_lin.start, cmd_ang.stop)
        priv_start = layout.privileged_slice.start
        self.obs_base_lin_vel_dim = 3
        self.obs_base_lin_vel_range = (priv_start, priv_start + 3)
        self.obs_foot_clearance_dim = 4
        self.obs_foot_clearance_range = (priv_start + 3, priv_start + 7)

        self.sim.render_interval = self.decimation
        # Pin PhysX + legacy (non-Newton-native) actuator execution like every Cerberus run.
        pin_physx(self.sim)

        self.scene.contact_sensor.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation
        self.scene.height_scanner_small.update_period = self.sim.dt * self.decimation
        self.scene.mid360.update_period = self.sim.dt * self.decimation

        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        uniform_proportion = 1.0 / len(sub_terrains)
        for sub_terrain in sub_terrains.values():
            sub_terrain.proportion = uniform_proportion


def _make_play(cfg) -> None:
    """Deterministic eval variant: small scene, no physical randomization/pushes, fixed reset pose."""
    cfg.is_play_env = True
    cfg.scene.num_envs = 16
    for name in (
        "randomize_rigid_body_mass_base",
        "randomize_rigid_body_mass_others",
        "randomize_com_positions",
        "randomize_push_robot",
        "randomize_rigid_body_material",
        "randomize_motor_zero_offset",
    ):
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)
    if getattr(cfg.events, "reset_robot_joints", None) is not None:
        cfg.events.reset_robot_joints.params = {
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        }
    if getattr(cfg.events, "reset_base", None) is not None:
        cfg.events.reset_base.params = {
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }


@configclass
class Go2LocoEnvCfg_PLAY(Go2LocoEnvCfg):
    """Play/eval variant of the flat arm-stowed JEPLO Lab 3.0 task."""

    is_play_env: bool = True

    def __post_init__(self):
        super().__post_init__()
        _make_play(self)


__all__ = [
    "BASE_PRIM_PATH",
    "EventCfg",
    "Go2LocoEnvCfg",
    "Go2LocoEnvCfg_PLAY",
    "Go2LocoSceneCfg",
    "RewardCfg",
]
