# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-base joint-command showcase for two Type 1B and one Type 2 transmission."""

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp


@configclass
class BipedalLegSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
        # The authored zero-pose foot reaches z=-1.136 m; keep this fixed-base showcase clear of the floor.
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.4)),
    )
    robot: ArticulationCfg = MISSING
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=2000.0),
    )


@configclass
class ActionsCfg:
    joint_position = mdp.BipedalLegSe3JointPositionActionCfg(asset_name="robot")


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        output_joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        output_joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class TransmissionCfg(ObsGroup):
        hip_length = ObsTerm(func=mdp.actuator_position, params={"actuator_name": "hip_pitch"})
        hip_speed = ObsTerm(func=mdp.actuator_velocity, params={"actuator_name": "hip_pitch"})
        hip_health = ObsTerm(func=mdp.four_bar_health, params={"actuator_name": "hip_pitch"})
        knee_length = ObsTerm(func=mdp.actuator_position, params={"actuator_name": "knee_pitch"})
        knee_speed = ObsTerm(func=mdp.actuator_velocity, params={"actuator_name": "knee_pitch"})
        knee_health = ObsTerm(func=mdp.four_bar_health, params={"actuator_name": "knee_pitch"})
        ankle_length = ObsTerm(func=mdp.actuator_position, params={"actuator_name": "ankle"})
        ankle_speed = ObsTerm(func=mdp.actuator_velocity, params={"actuator_name": "ankle"})
        ankle_jacobian_det = ObsTerm(func=mdp.transmission_jacobian_det, params={"actuator_name": "ankle"})
        ankle_jacobian_cond = ObsTerm(func=mdp.transmission_jacobian_cond, params={"actuator_name": "ankle"})
        ankle_singularity = ObsTerm(func=mdp.transmission_singularity, params={"actuator_name": "ankle"})
        ankle_limit_margin = ObsTerm(func=mdp.position_limit_margin, params={"actuator_name": "ankle"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    transmission: TransmissionCfg = TransmissionCfg()


@configclass
class EventCfg:
    # Reset output AND display DOFs before deriving display poses from the new measured output state.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_displays = EventTerm(func=mdp.reset_bipedal_leg_displays, mode="reset")
    sync_hip_displays = EventTerm(
        func=mdp.sync_parallel_transmission_display_joints,
        mode="interval",
        interval_range_s=(1.0 / 60.0, 1.0 / 60.0),
        params={"actuator_name": "hip_pitch"},
    )
    sync_knee_displays = EventTerm(
        func=mdp.sync_parallel_transmission_display_joints,
        mode="interval",
        interval_range_s=(1.0 / 60.0, 1.0 / 60.0),
        params={"actuator_name": "knee_pitch"},
    )
    sync_ankle_displays = EventTerm(
        func=mdp.sync_parallel_transmission_display_joints,
        mode="interval",
        interval_range_s=(1.0 / 60.0, 1.0 / 60.0),
        params={"actuator_name": "ankle"},
    )


@configclass
class RewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=1.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class BipedalLegEnvCfg(ManagerBasedRLEnvCfg):
    """Teleoperation/validation environment, not a locomotion or foot-pose IK task."""

    scene: BipedalLegSceneCfg = BipedalLegSceneCfg(num_envs=16, env_spacing=2.0, clone_in_fabric=False)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    commands = None
    curriculum = None
    output_joint_names: list[str] | None = None

    def __post_init__(self):
        # Explicit output PD needs a small physics step for this asset's low joint inertias.
        # Keep keyboard commands and display synchronization at 60 Hz.
        self.decimation = 16
        self.episode_length_s = 30.0
        self.sim.dt = 1.0 / 960.0
        self.sim.render_interval = self.decimation
        self.viewer.eye = (1.6, 1.6, 0.6)
        self.viewer.lookat = (0.0, 0.0, -0.4)
        if self.output_joint_names is not None:
            # SceneEntityCfg resolves IDs in-place: each observation needs its own instance.
            for term in (self.observations.policy.output_joint_pos, self.observations.policy.output_joint_vel):
                term.params["asset_cfg"] = SceneEntityCfg(
                    "robot", joint_names=list(self.output_joint_names), preserve_order=True
                )
        self.teleop_devices = DevicesCfg(
            devices={
                "keyboard": Se3KeyboardCfg(
                    gripper_term=False, pos_sensitivity=0.05, rot_sensitivity=0.02, sim_device=self.sim.device
                )
            }
        )
