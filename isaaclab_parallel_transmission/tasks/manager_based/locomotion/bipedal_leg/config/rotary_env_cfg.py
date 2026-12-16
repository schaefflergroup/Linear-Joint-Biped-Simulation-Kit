# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Output-joint-angle (rotary command) locomotion, with full/fast PPO and AMP profiles."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG,
)

from .. import mdp
from ..constants import (
    AMP_BASE_ANGULAR_VELOCITY_SCALE,
    AMP_BASE_LINEAR_VELOCITY_SCALE,
    AMP_HISTORY_LENGTH,
    AMP_JOINT_POSITION_SCALE,
    AMP_JOINT_VELOCITY_SCALE,
    DEFAULT_MOTION_FILE,
    FOOT_BODY_NAMES,
    POLICY_HISTORY_LENGTH,
    TRANSMISSION_NAMES,
)


def output_joints_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES, preserve_order=True)


def feet_cfg(name: str = "robot") -> SceneEntityCfg:
    return SceneEntityCfg(name, body_names=FOOT_BODY_NAMES, preserve_order=True)


@configclass
class SchaefflerSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", static_friction=1.0, dynamic_friction=1.0, restitution=0.0
        ),
    )
    robot = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    height_scanner: RayCasterCfg | None = None
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class CommandsCfg:
    # Match the native running window (source frames 64:155) selected by the AMP
    # manifest. Lateral/turning commands are not represented by this one clip.
    # If turning/lateral ranges are enabled, retain an explicit straight population.
    # A zero mixing probability recovers uniform sampling without extra RNG draws.
    base_velocity = mdp.MixedVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.0,
        rel_straight_envs=0.5,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.MixedVelocityCommandCfg.Ranges(lin_vel_x=(3.0, 6.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.SchaefflerJointPositionActionCfg(
        asset_name="robot",
        joint_names=SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
        preserve_order=True,
        scale={".*_(hip|knee|ankle)_pitch_revol_jnt": 0.5, ".*_(hip|ankle)_(roll|yaw)_revol_jnt": 0.2},
        use_default_offset=True,
        transmission_names=TRANSMISSION_NAMES,
    )


@configclass
class PolicyCfg(ObsGroup):
    # 15 samples of 42 proprioceptive values plus the current 3-D command = 633.
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": output_joints_cfg()},
        history_length=POLICY_HISTORY_LENGTH,
        noise=Unoise(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": output_joints_cfg()},
        history_length=POLICY_HISTORY_LENGTH,
        scale=0.05,
        noise=Unoise(n_min=-0.5, n_max=0.5),
    )
    actions = ObsTerm(func=mdp.last_action, history_length=POLICY_HISTORY_LENGTH)
    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel, history_length=POLICY_HISTORY_LENGTH, noise=Unoise(n_min=-0.1, n_max=0.1)
    )
    projected_gravity = ObsTerm(
        func=mdp.projected_gravity, history_length=POLICY_HISTORY_LENGTH, noise=Unoise(n_min=-0.03, n_max=0.03)
    )
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    enable_corruption = True
    concatenate_terms = True


@configclass
class CriticCfg(PolicyCfg):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    enable_corruption = False


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class AmpObservationsCfg(ObservationsCfg):
    @configclass
    class AmpCfg(ObsGroup):
        # One term is essential: stack whole frames, not separate joint/velocity histories.
        frame = ObsTerm(
            func=mdp.amp_frame,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
                    body_names=FOOT_BODY_NAMES,
                    preserve_order=True,
                ),
                "joint_position_scale": AMP_JOINT_POSITION_SCALE,
                "joint_velocity_scale": AMP_JOINT_VELOCITY_SCALE,
                "base_linear_velocity_scale": AMP_BASE_LINEAR_VELOCITY_SCALE,
                "base_angular_velocity_scale": AMP_BASE_ANGULAR_VELOCITY_SCALE,
            },
            history_length=AMP_HISTORY_LENGTH,
        )
        enable_corruption = False
        concatenate_terms = True

    amp: AmpCfg = AmpCfg()


@configclass
class EventsCfg:
    # SFL01 reference ranges. Contact friction is separate from actuator friction.
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    joint_zero = EventTerm(
        func=mdp.RandomizeJointDefaultPosition,
        mode="startup",
        params={"asset_cfg": output_joints_cfg(), "action_name": "joint_pos", "position_range": (-0.01, 0.01)},
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )
    # Ordered reset: defaults/jitter, optional reference state, displays, foot clearance.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_root = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)}, "velocity_range": {}},
    )
    reset_outputs = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": output_joints_cfg(), "position_range": (-0.02, 0.02), "velocity_range": (0.0, 0.0)},
    )
    reset_reference = EventTerm(
        func=mdp.ResetFromMotion,
        mode="reset",
        params={
            "asset_cfg": output_joints_cfg(),
            "motion_file": DEFAULT_MOTION_FILE,
            "reference_probability": 0.5,
            "command_name": "base_velocity",
        },
    )
    reset_displays = EventTerm(
        func=mdp.reset_bipedal_leg_displays, mode="reset", params={"actuator_names": TRANSMISSION_NAMES}
    )
    reset_foot_clearance = EventTerm(
        func=mdp.ResetRootHeightForFootClearance,
        mode="reset",
        params={"asset_cfg": feet_cfg(), "min_clearance": 0.005, "max_lift": 0.1},
    )


@configclass
class RewardsCfg:
    """SFL01-derived running objective, with Schaeffler selections and inactive reward alternatives."""

    # Broad startup feedback, then progressively tighter exp(-sigma * squared error).
    # At 24 policy steps per rollout, warm up for 1k iterations and tighten by 5k.
    # The optional precision mixture is shared by all profiles but disabled by default.
    track_linear_velocity = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp_with_curriculum,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sigma": 0.1,
            "final_sigma": 2.0,
            "warmup_steps": 24000,
            "ramp_steps": 96000,
            "step_offset": 0,
            "precision_sigma": 2.0,
            "precision_fraction": 0.0,
        },
    )
    track_angular_velocity = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=0.5, params={"command_name": "base_velocity", "sigma": 5.0}
    )
    # Opt-in travel-direction shaping; preserves existing PPO/AMP objectives until weighted on.
    base_motion_direction = RewTerm(
        func=mdp.BaseMotionDirection,
        weight=0.0,
        params={"command_name": "base_velocity", "window_s": 0.6, "angle_std": 0.15, "min_speed": 0.2},
    )
    # Independent opt-in alternatives: do not silently replace the existing tracking objectives.
    track_com_linear_velocity = RewTerm(
        func=mdp.TrackComLinearVelocity,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "window_s": 0.6,
            "sigma": 0.1,
            "final_sigma": 2.0,
            "warmup_steps": 24000,
            "ramp_steps": 96000,
            "step_offset": 0,
            "precision_sigma": 2.0,
            "precision_fraction": 0.0,
        },
    )
    track_com_yaw_rate = RewTerm(
        func=mdp.TrackComYawRate,
        weight=0.0,
        params={"command_name": "base_velocity", "window_s": 0.6, "sigma": 5.0, "min_speed": 0.2},
    )
    # Permit the reference's running lean instead of requiring a perfectly upright torso.
    base_orientation = RewTerm(
        func=mdp.base_orientation, weight=1.0, params={"roll_tolerance": 0.15, "pitch_tolerance": 0.4}
    )
    # Ground-calibrated reference root Z is 1.087-1.226 m. This band also includes
    # the 1.11 m nominal standing pose without prescribing a vertical trajectory.
    base_height = RewTerm(func=mdp.base_height_tracking, weight=0.4, params={"target_height": 1.15, "tolerance": 0.1})
    # Standing-only shaping returns a constant while moving, so keep it inactive.
    feet_position = RewTerm(
        func=mdp.feet_position,
        weight=0.0,
        params={
            "asset_cfg": feet_cfg(),
            "command_name": "base_velocity",
            "stand_threshold": 0.1,
            # Right then left, relative to the base at the nominal (-0.25, 0.5, -0.25) rad pitch pose.
            "target_positions": ((0.0556, -0.12, -1.0293), (0.0556, 0.12, -1.0293)),
        },
    )
    feet_orientation = RewTerm(
        func=mdp.feet_orientation_in_contact,
        weight=-0.25,
        params={
            "asset_cfg": feet_cfg(),
            "sensor_cfg": feet_cfg("contact_forces"),
            "command_name": "base_velocity",
            "stand_threshold": 0.1,
            "roll_tolerance": 0.1,
            "pitch_tolerance": 0.35,
            "force_threshold": 1.0,
        },
    )
    leg_joint_position = RewTerm(
        func=mdp.joint_deviation_exp,
        weight=0.3,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_(hip_roll|hip_yaw|ankle_roll)_revol_jnt"], preserve_order=True
            ),
            "scale": 3.0,
        },
    )
    feet_contact = RewTerm(
        func=mdp.feet_contact_fixed,
        # Walking-only alternative: single support must not be preferred over running flight.
        weight=0.0,
        params={
            "sensor_cfg": feet_cfg("contact_forces"),
            "command_name": "base_velocity",
            "stand_threshold": 0.1,
            "force_threshold": 5.0,
        },
    )
    # Provisional running cadence: no extra touchdown bonus beyond 0.4 s flight.
    # Tune against actual contact traces; the reference NPZ has no contact labels.
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=10.0,
        params={
            "sensor_cfg": feet_cfg("contact_forces"),
            "command_name": "base_velocity",
            "threshold": 0.2,
            "max_air_time": 0.4,
        },
    )
    feet_air_time_dense = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.0,  # Also single-support-only; keep available without biasing running duty factor.
        params={"sensor_cfg": feet_cfg("contact_forces"), "command_name": "base_velocity", "threshold": 0.25},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-1.0,
        params={"sensor_cfg": feet_cfg("contact_forces"), "tangential_threshold": 2.0, "normal_threshold": 1.0},
    )
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": output_joints_cfg()})
    # Provisional measured-angle bands cover the running reference with margin.
    # Keep physical/target limits unchanged so position error can still generate torque.
    ankle_pitch_range = RewTerm(
        func=mdp.joint_pos_range_l2,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["right_ankle_pitch_revol_jnt", "left_ankle_pitch_revol_jnt"], preserve_order=True
            ),
            "lower": -0.8,
            "upper": 0.4,
        },
    )
    ankle_roll_range = RewTerm(
        func=mdp.joint_pos_range_l2,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["right_ankle_roll_revol_jnt", "left_ankle_roll_revol_jnt"], preserve_order=True
            ),
            "lower": -0.5,
            "upper": 0.5,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={"sensor_cfg": feet_cfg("contact_forces"), "asset_cfg": feet_cfg(), "spin_radius": 0.1},
    )
    joint_velocity = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-5, params={"asset_cfg": output_joints_cfg()})
    joint_acceleration = RewTerm(func=mdp.joint_acc_l2, weight=-1.25e-8, params={"asset_cfg": output_joints_cfg()})
    # 4,800 control steps = 48 simulated seconds here, not 4,800 PPO epochs.
    action_rate = RewTerm(
        func=mdp.action_rate_with_curriculum,
        weight=-0.06,
        params={"start_scale": 0.1, "power": 0.8, "interval_steps": 4800},
    )
    action_smoothness = RewTerm(
        func=mdp.ActionSmoothnessWithCurriculum,
        weight=-0.04,
        params={"start_scale": 0.1, "power": 0.8, "interval_steps": 4800},
    )
    torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-6, params={"asset_cfg": output_joints_cfg()})
    termination = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # Humanoid-Gym alternatives, disabled for now. These reference distance bands
    # are not tuned for Schaeffler running and measure link origins, not collider clearance.
    feet_distance = RewTerm(
        func=mdp.feet_distance,
        weight=0.0,
        params={"asset_cfg": feet_cfg(), "min_dist": 0.2, "max_dist": 0.5},
    )
    knee_distance = RewTerm(
        func=mdp.knee_distance,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["right_knee_cd_link", "left_knee_cd_link"], preserve_order=True
            ),
            "min_dist": 0.2,
            "max_dist": 0.25,  # Humanoid-Gym uses half the foot upper bound for knees.
        },
    )

    # Available but inactive in SFL01. Choose weights deliberately; do not enable
    # both raw and curriculum variants or the duplicate sliding alias together.
    feet_air_time_similarity = RewTerm(
        func=mdp.feet_air_time_similarity,
        weight=0.0,
        params={"sensor_cfg": feet_cfg("contact_forces"), "scale": 4.0, "min_air_time": 0.0},
    )
    feet_contact_legacy = RewTerm(
        func=mdp.feet_contact,
        weight=0.0,
        params={"sensor_cfg": feet_cfg("contact_forces"), "command_name": "base_velocity", "stand_threshold": 0.1},
    )
    feet_regulation = RewTerm(
        func=mdp.feet_regulation,
        weight=0.0,
        params={"asset_cfg": feet_cfg(), "ankle_height": 0.0807, "base_height_target": 1.11},
    )
    feet_landing_velocity = RewTerm(
        func=mdp.feet_landing_velocity,
        weight=0.0,
        params={"asset_cfg": feet_cfg(), "sensor_cfg": feet_cfg("contact_forces"), "velocity_threshold": 0.25},
    )
    feet_z_velocity = RewTerm(func=mdp.feet_z_velocity, weight=0.0, params={"asset_cfg": feet_cfg()})
    foot_sound_suppression = RewTerm(
        func=mdp.FootSoundSuppression, weight=0.0, params={"asset_cfg": feet_cfg(), "max_delta": 0.5}
    )
    energy_cost = RewTerm(func=mdp.energy_cost, weight=0.0, params={"asset_cfg": output_joints_cfg()})
    energy_cost_curriculum = RewTerm(
        func=mdp.energy_cost_with_curriculum,
        weight=0.0,
        params={"asset_cfg": output_joints_cfg(), "start_scale": 0.1, "power": 0.8, "interval_steps": 4800},
    )
    action_rate_raw = RewTerm(func=mdp.action_rate_l2, weight=0.0)
    action_smoothness_raw = RewTerm(func=mdp.ActionSmoothness, weight=0.0)
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=0.0,
        params={
            "asset_cfg": output_joints_cfg(),
            "command_name": "base_velocity",
            "command_threshold": 0.1,
        },
    )
    feet_slide_alias = RewTerm(
        func=mdp.penalize_foot_stumble,
        weight=0.0,
        params={"sensor_cfg": feet_cfg("contact_forces"), "asset_cfg": feet_cfg()},
    )
    # No waist/arm DOFs exist on Schaeffler. mdp.reward_waist_pos remains available for a
    # robot with a real waist; do not bind it to unrelated Schaeffler joints.
    # Original baseline penalties are retained as disabled alternatives.
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=0.0)
    angular_velocity_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=0.0)
    orientation = RewTerm(func=mdp.flat_orientation_l2, weight=0.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    body_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", ".*_knee_cd_link"]),
            "threshold": 1.0,
        },
    )
    low_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.55})
    orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class SchaefflerBipedalLegFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: SchaefflerSceneCfg = SchaefflerSceneCfg(num_envs=64, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.sim.dt = 0.001
        self.decimation = 10
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.episode_length_s = 20.0
        self.viewer.eye = (5.0, 5.0, 3.0)


@configclass
class SchaefflerBipedalLegFastFlatEnvCfg(SchaefflerBipedalLegFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.transmission_names = ()
        self.events.reset_displays = None


def configure_play(cfg: SchaefflerBipedalLegFlatEnvCfg) -> None:
    cfg.scene.num_envs = 1
    # String defaults allow Hydra overrides of these optional viewer fields.
    cfg.viewer.asset_name = "robot"
    cfg.viewer.body_name = "right_ankle_3_link"
    cfg.observations.policy.enable_corruption = False
    cfg.rewards.track_linear_velocity.params["sigma"] = cfg.rewards.track_linear_velocity.params["final_sigma"]
    cfg.rewards.track_com_linear_velocity.params["sigma"] = cfg.rewards.track_com_linear_velocity.params["final_sigma"]
    cfg.events.reset_root = None
    cfg.events.reset_outputs = None
    cfg.events.reset_reference = None
    cfg.events.physics_material = None
    cfg.events.joint_zero = None
    cfg.events.base_com = None
    cfg.events.push_robot = None


@configclass
class SchaefflerBipedalLegFlatEnvCfg_PLAY(SchaefflerBipedalLegFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastFlatEnvCfg_PLAY(SchaefflerBipedalLegFastFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegAmpEnvCfg(SchaefflerBipedalLegFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegFastAmpEnvCfg(SchaefflerBipedalLegFastFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegAmpEnvCfg_PLAY(SchaefflerBipedalLegAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastAmpEnvCfg_PLAY(SchaefflerBipedalLegFastAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)
