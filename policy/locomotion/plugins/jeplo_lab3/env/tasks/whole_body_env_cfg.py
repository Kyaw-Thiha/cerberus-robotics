# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Derived for the whole-body joint controller task.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Whole-body (legs + arm) joint controller env config on the JEPLO Lab 3.0 port.

Derives from ``Go2LocoEnvCfg``: flat terrain, 18-D joint-offset actions and the 77-D frame of
``joint_body_layout``; ``terrain_sensor: none`` leaves the Mid360 unread (zero depth).
UNTESTED IN SIMULATOR (CPU-only session; pure helper parts tested on CPU).
"""

from __future__ import annotations

from copy import deepcopy

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from common.cerberus_description.go2_arx5_spec import TCP_BODY_NAME
from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout
from policy.interfaces.body_command import DEFAULT_ARM_MODE, arm_mode
from policy.locomotion.tasks.whole_body_v1.config import (
    config_hash,
    ground_terrain_proportions,
    load_config,
    validate_config,
)
from policy.locomotion.tasks.whole_body_v1.stages import stage_spec

from ..joint_names import ARM_JOINT_NAMES, POLICY_JOINT_NAMES
from ..terrain.parkour_terrains_cfg import PARKOUR_TERRAINS_CFG
from .go2_loco_env_cfg import EventCfg, Go2LocoEnvCfg, Go2LocoSceneCfg, _make_play
from .whole_body_events import randomize_payload_mass as randomize_payload_mass_event
from .whole_body_events import randomize_push_robot as randomize_push_robot_event


def _flat_terrain_generator():
    """Parkour generator restricted to the flat substrate (keeps the base env terrain names)."""
    generator = deepcopy(PARKOUR_TERRAINS_CFG)
    flat = deepcopy(PARKOUR_TERRAINS_CFG.sub_terrains["parkour_flat"])
    flat.proportion = 1.0
    generator.sub_terrains = {"parkour_flat": flat}
    return generator


def _mixed_terrain_generator(ground: dict):
    """Flat substrate plus the configured hard terrains sharing the non-flat proportion equally."""
    generator = deepcopy(PARKOUR_TERRAINS_CFG)
    proportions = ground_terrain_proportions(ground)
    for name in proportions:
        if name not in PARKOUR_TERRAINS_CFG.sub_terrains:
            raise ValueError(f"ground terrain {name!r} is not in the parkour terrain set")
    sub_terrains = {}
    for name, proportion in proportions.items():
        terrain = deepcopy(PARKOUR_TERRAINS_CFG.sub_terrains[name])
        terrain.proportion = proportion
        sub_terrains[name] = terrain
    generator.sub_terrains = sub_terrains
    return generator


@configclass
class WholeBodyEventCfg(EventCfg):
    """JEPLO events plus the startup hand payload mass and the gated push."""

    randomize_payload_mass = EventTerm(
        func=randomize_payload_mass_event,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TCP_BODY_NAME),
            "mass_range": (0.0, 0.6),
            "fraction": 0.5,
            "seed": 42,
        },
    )
    randomize_push_robot = EventTerm(
        func=randomize_push_robot_event,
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


@configclass
class WholeBodyEnvCfg(Go2LocoEnvCfg):
    """Task config: joint body task YAML (``config_name``), stage and play variant."""

    config_name: str = "joint_body_v1"
    stage: str = "short"
    play: bool = False

    arm_config: dict | None = None
    arm_occlusion_mask: bool = True
    body_config: dict | None = None
    config_hash: str = ""
    hand_goal_seen: bool = True
    hand_rewards: bool = True
    arm_driver: str = "policy"
    terrain_sensor: str = "lidar"
    network: str = "jeplo_cts"
    warm_start: bool = True
    reward_table: str = "jeplo_plus_hand"
    arm_mode: str = ""

    scene: Go2LocoSceneCfg = Go2LocoSceneCfg(num_envs=4096, env_spacing=10, replicate_physics=True)
    events: WholeBodyEventCfg = WholeBodyEventCfg()

    def __post_init__(self):
        body_cfg = load_config(self.config_name)
        validate_config(body_cfg)
        self.body_config = body_cfg
        self.config_hash = config_hash(body_cfg)
        switches = body_cfg["switches"]
        self.hand_goal_seen = bool(switches["hand_goal_seen"])
        self.hand_rewards = bool(switches["hand_rewards"])
        self.arm_driver = str(switches["arm_driver"])
        self.terrain_sensor = str(switches["terrain_sensor"])
        self.network = str(switches["network"])
        self.warm_start = bool(switches["warm_start"])
        self.reward_table = str(switches["reward_table"])

        self.arm_aware = True
        self.arm_interface = "joint_targets"
        self.is_play_env = bool(self.play)
        self.action_space = len(POLICY_JOINT_NAMES) + len(ARM_JOINT_NAMES)
        self.action_scale = float(body_cfg["robot"]["leg_action_scale"])

        super().__post_init__()

        layout = joint_body_layout(history_length=int(self.num_obs_hist), height_scan_dim=300)
        self.obs_proprio_dim = layout.frame_dim
        self.obs_proprio_hist_dim = layout.proprio_hist_dim
        self.obs_height_scan_dim = layout.height_scan_dim
        self.obs_priv_dim = layout.priv_dim
        self.obs_critic_proprio_dim = layout.critic_proprio_dim
        self.observation_space = layout.observation_space
        self.obs_proprio_hist_range = layout.obs_proprio_hist_range
        self.obs_height_scan_range = layout.obs_height_scan_range
        self.obs_priv_range = layout.obs_priv_range
        self.obs_critic_proprio_range = layout.obs_critic_proprio_range
        self.obs_curr_proprio_range = layout.obs_curr_proprio_range
        assert self.observation_space == layout.observation_space

        ground = body_cfg.get("ground") or {}
        self.arm_mode = arm_mode(self.arm_mode or ground.get("arm_mode", DEFAULT_ARM_MODE))
        if "hard_share" in ground and float(ground["hard_share"]) > 0.0 and not self.play:
            self.scene.terrain.terrain_generator = _mixed_terrain_generator(ground)
        else:
            self.scene.terrain.terrain_generator = _flat_terrain_generator()

        stage = stage_spec(body_cfg, self.stage)
        payload = self.events.randomize_payload_mass
        if payload is not None:
            payload.params["mass_range"] = tuple(float(v) for v in body_cfg["disturbances"]["payload_mass_kg"])
            payload.params["fraction"] = float(stage["payload_probability"])

        if self.terrain_sensor not in ("lidar", "none"):
            raise ValueError(f"unknown terrain_sensor {self.terrain_sensor!r}")

        if self.play:
            _make_whole_body_play(self)


def _make_whole_body_play(cfg: WholeBodyEnvCfg) -> None:
    """Deterministic play variant: small scene, no randomization, zero startup payload."""
    _make_play(cfg)
    payload = getattr(cfg.events, "randomize_payload_mass", None)
    if payload is not None:
        payload.params["fraction"] = 0.0


@configclass
class WholeBodyEnvCfg_PLAY(WholeBodyEnvCfg):
    """Play/eval variant of the whole-body joint controller task."""

    play: bool = True


__all__ = [
    "WholeBodyEnvCfg",
    "WholeBodyEnvCfg_PLAY",
    "WholeBodyEventCfg",
    "_flat_terrain_generator",
    "_mixed_terrain_generator",
]
