# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base manager-based manipulator showcase for pitch/roll parallel-transmission actuators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.devices.openxr import XrCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg, SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

import isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.mdp as mdp
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.ui import (
    ParallelTransmissionShowcaseWindow,
)


@configclass
class ParallelTransmissionShowcaseSceneCfg(InteractiveSceneCfg):
    """Scene skeleton for a manipulator with a pitch/roll parallel-transmission actuator."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    # Populated by robot-specific configs under ``config/<robot>``.
    robot: ArticulationCfg = MISSING

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=2000.0),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP.

    Robot-specific configs populate these fields. The joint-position Franka variant uses a hybrid
    normal-joint plus actuator-space action layout, while the IK variant replaces the action surface with
    a relative SE(3) IK command.
    """

    arm_action: ActionTermCfg | None = None
    actuator_position: ActionTermCfg | None = None
    gripper_action: ActionTermCfg | None = None


@configclass
class ObservationsCfg:
    """Observation specifications for transmission telemetry."""

    @configclass
    class PolicyCfg(ObsGroup):
        output_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        output_joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        actuator_position = ObsTerm(func=mdp.actuator_position)
        actuator_velocity = ObsTerm(func=mdp.actuator_velocity)
        jacobian_det = ObsTerm(func=mdp.transmission_jacobian_det)
        jacobian_cond = ObsTerm(func=mdp.transmission_jacobian_cond)
        singularity = ObsTerm(func=mdp.transmission_singularity)
        limit_margin = ObsTerm(func=mdp.position_limit_margin)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset and optional visual-display synchronization events."""

    reset_transmission_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    sync_display_joints = EventTerm(
        func=mdp.sync_parallel_transmission_display_joints,
        mode="interval",
        interval_range_s=(1.0 / 60.0, 1.0 / 60.0),
        params={
            "asset_name": "robot",
            "actuator_name": "parallel_transmission",
        },
    )


@configclass
class RewardsCfg:
    """Minimal reward terms so the showcase can run through the RL env path."""

    alive = RewTerm(func=mdp.is_alive, weight=1.0)


@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class ParallelTransmissionShowcaseEnvCfg(ManagerBasedRLEnvCfg):
    """Base config for pitch/roll parallel-transmission manipulator showcase tasks.

    Robot-specific configs should inherit from this class, set ``scene.robot``, and provide the
    output joint names for the concrete robot.
    """

    actuator_type: str = "linear"
    output_joint_names: Sequence[str] | None = None
    """Output joints used by observation and reset terms, in the configured reporting order."""

    # Use the USD clone path for the showcase. This keeps the UI/debug workflow predictable and avoids Fabric clone
    # compatibility issues with robot assets while still supporting multiple environments.
    scene: ParallelTransmissionShowcaseSceneCfg = ParallelTransmissionShowcaseSceneCfg(
        num_envs=64, env_spacing=2.5, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    commands = None
    curriculum = None

    xr: XrCfg = XrCfg(
        anchor_pos=(-0.1, -0.5, -1.05),
        anchor_rot=(0.866, 0.0, 0.0, -0.5),
    )

    def __post_init__(self) -> None:
        self.ui_window_class_type = ParallelTransmissionShowcaseWindow

        self.decimation = 2
        self.episode_length_s = 30.0
        self.viewer.eye = (2.5, 2.0, 1.6)
        self.viewer.lookat = (0.35, 0.0, 0.35)
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation

        self._configure_output_joint_terms()

    def _configure_output_joint_terms(self) -> None:
        if self.output_joint_names is None:
            return

        def make_output_joint_cfg() -> SceneEntityCfg:
            # Keep each term's entity config independent; SceneEntityCfg mutates ids during manager resolution.
            return SceneEntityCfg("robot", joint_names=list(self.output_joint_names), preserve_order=True)

        self.observations.policy.output_joint_pos.params["asset_cfg"] = make_output_joint_cfg()
        self.observations.policy.output_joint_vel.params["asset_cfg"] = make_output_joint_cfg()
        self.events.reset_transmission_joints.params["asset_cfg"] = make_output_joint_cfg()
