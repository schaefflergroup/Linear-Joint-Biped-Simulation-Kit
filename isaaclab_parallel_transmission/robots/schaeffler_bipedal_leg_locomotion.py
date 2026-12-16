# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Floating-base variants of the calibrated Schaeffler biped using the locomotion USD.

Transmission geometry, position/effort limits, masses, and collision shapes are inherited.
Spawn-time filters exclude display rods and overlapping internal assemblies from self-contact, not terrain contact.
Hip/ankle gains and velocity limits are explicit simulation settings shared by all locomotion profiles.
The dedicated USD has its world joint disabled and articulation APIs on base_link.
The initial pose/height are starting values for flat-ground validation, not a
hardware-calibrated standing controller. The full profile needs physics-rate
display synchronization; the fast profile keeps the display drives at zero.
"""

from dataclasses import fields

from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg

from isaaclab_parallel_transmission.actuators import (
    DelayedDualLinearPitchRollActuatorCfg,
    DelayedFastDualLinearPitchRollActuatorCfg,
    DelayedFastLinearFourBarRevoluteActuatorCfg,
    DelayedFrictionImplicitActuatorCfg,
    DelayedLinearFourBarRevoluteActuatorCfg,
    DriveFeedbackCfg,
    DualLinearPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
    TanhFrictionCfg,
)
from isaaclab_parallel_transmission.assets import ROBOT_ASSET_DIR

from .schaeffler_bipedal_leg import (
    SCHAEFFLER_BIPEDAL_LEG_CFG,
    SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES,
    SCHAEFFLER_BIPEDAL_LEG_FAST_CFG,
    SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
)

__all__ = [
    "SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG",
]


# Provisional rad/s cap, above the retained running clip's 16.4 rad/s peak.
_OUTPUT_VELOCITY_LIMIT = 20.0

# Collidable display bodies in the calibrated locomotion USD (12 per leg).
# Hip AD/CD, knee CD, and ankle 6 are physical-chain links, not display rods.
_DISPLAY_COLLISION_BODY_NAMES = tuple(
    f"{side}_{name}"
    for side in ("right", "left")
    for name in (
        "hip_pitch_be1_link",
        "hip_pitch_be2_link",
        "hip_pitch_rod_ab_link",
        "hip_pitch_rod_bc_link",
        "knee_ba_link",
        "knee_bc_link",
        f"knee_{'eb' if side == 'right' else 'be'}1_link",
        f"knee_{'eb' if side == 'right' else 'be'}2_link",
        "ankle_1_link",
        "ankle_2_link",
        "ankle_4_link",
        "ankle_5_link",
    )
)

# These interlocking assemblies overlap across an intermediate link, so PhysX's
# direct-joint collision suppression does not cover them. Keep other physical pairs.
_INTERNAL_COLLISION_BODY_PAIRS = tuple(
    pair
    for side in ("right", "left")
    for pair in (
        ("base_link", f"{side}_hip_yaw_link"),
        (f"{side}_hip_yaw_link", f"{side}_hip_pitch_rod_cd_link"),
        (f"{side}_knee_cd_link", f"{side}_ankle_3_link"),
    )
)


@sim_utils.clone
def spawn_schaeffler_bipedal_leg_locomotion(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Apply calibrated self-contact exclusions before cloning/physics replication.

    Keep source layers, collision shapes, terrain contacts, and other physical-link
    pairs unchanged, including foot-foot and cross-leg pairs. The articulation's
    self-collision switch remains controlled by ``cfg``.
    """
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    names = (*_DISPLAY_COLLISION_BODY_NAMES, *(name for pair in _INTERNAL_COLLISION_BODY_PAIRS for name in pair))
    bodies = {name: prim.GetChild(name) for name in names}
    missing = [name for name, body in bodies.items() if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI)]
    if missing:
        raise ValueError(f"Schaeffler self-collision bodies are missing or not rigid bodies: {missing}")
    targets = [body.GetPath() for body in Usd.PrimRange(prim) if body.HasAPI(UsdPhysics.RigidBodyAPI)]
    for name in _DISPLAY_COLLISION_BODY_NAMES:
        body = bodies[name]
        # Pair filtering is symmetric: earlier rods already exclude this rod.
        targets.remove(body.GetPath())
        relation = UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel()
        for target in targets:
            relation.AddTarget(target)  # Preserve any exclusions already authored in the USD.
    for first, second in _INTERNAL_COLLISION_BODY_PAIRS:
        relation = UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel()
        relation.AddTarget(bodies[second].GetPath())
    return prim


SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_CFG.copy()
SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.auto_sync_display_joints = True
SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_FAST_CFG.copy()

for _cfg in (SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG, SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG):
    # Wrap the standard spawner only for self-contact filtering; the showcase is unchanged.
    _cfg.spawn.func = spawn_schaeffler_bipedal_leg_locomotion
    _cfg.spawn.usd_path = f"{ROBOT_ASSET_DIR}/Schaeffler/bipedal/sfl_wholebody_locomotives/robot/robot.usd"
    _cfg.spawn.articulation_props.fix_root_link = False
    _cfg.spawn.articulation_props.enabled_self_collisions = True
    _cfg.spawn.rigid_props.disable_gravity = False
    _cfg.spawn.activate_contact_sensors = True
    _cfg.soft_joint_pos_limit_factor = 0.95
    # Provisional output-space PD (N*m/rad, N*m*s/rad), matching hip pitch/knee.
    # Do not inherit the USD hip roll/yaw stiffness (~34,000 N*m/rad in PhysX).
    _cfg.actuators["hip_roll_yaw"].stiffness = 200.0
    _cfg.actuators["hip_roll_yaw"].damping = 20.0
    # Conservative ankle PD; keep the length-space matrices below matched to these gains.
    for _side in ("right", "left"):
        _cfg.actuators[f"{_side}_ankle"].output_joint_stiffness = [20.0, 20.0]
        _cfg.actuators[f"{_side}_ankle"].output_joint_damping = [1.0, 1.0]
    for _name, _actuator in _cfg.actuators.items():
        if _name != "display_joints":
            _actuator.velocity_limit_sim = _OUTPUT_VELOCITY_LIMIT
    # Swept over the full output-position ranges on both sides. These rounded
    # ratios exceed sampled max_q sum_i |J_display(q)[j, i]| by at least 20%.
    # Prismatic ratios are m/rad; rotary ratios are rad/rad. The ankle sweep
    # includes simultaneous pitch/roll motion at both signs of the output cap.
    # Revalidate test_display_speed_limits_cover_output_velocity_box if geometry changes.
    _cfg.actuators["display_joints"].velocity_limit_sim = {
        ".*_hip_pitch_be2_pres_jnt": 0.13 * _OUTPUT_VELOCITY_LIMIT,
        ".*_hip_pitch_be1_revol_jnt": 0.45 * _OUTPUT_VELOCITY_LIMIT,
        ".*_hip_pitch_rod_cd_revol_jnt": 1.70 * _OUTPUT_VELOCITY_LIMIT,
        ".*_hip_pitch_rod_daab_revol_jnt": 0.85 * _OUTPUT_VELOCITY_LIMIT,
        ".*_knee_(eb|be)2_pres_jnt": 0.055 * _OUTPUT_VELOCITY_LIMIT,
        ".*_knee_(eb|be)1_revol_jnt": 0.11 * _OUTPUT_VELOCITY_LIMIT,
        ".*_knee_ba_revol_jnt": 0.55 * _OUTPUT_VELOCITY_LIMIT,
        ".*_knee_cd_revol_jnt": 1.45 * _OUTPUT_VELOCITY_LIMIT,
        ".*_ankle_[lr]_pres_jnt": 0.11 * _OUTPUT_VELOCITY_LIMIT,
        ".*_ankle_[lr]_revol_jnt_pitch": 0.40 * _OUTPUT_VELOCITY_LIMIT,
        ".*_ankle_[lr]_revol_jnt_roll": 0.22 * _OUTPUT_VELOCITY_LIMIT,
        # These axes keep zero targets, independently of transmission motion.
        ".*_ankle_[lr]_revol_jnt_yaw": 10.0,
    }
    # About 20 mm nominal sole clearance; the task checks each randomized reset pose.
    _cfg.init_state.pos = (0.0, 0.0, 1.13)
    _cfg.init_state.joint_pos = {
        name: 0.0 for name in SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES + SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES
    }
    for _side in ("right", "left"):
        _cfg.init_state.joint_pos[f"{_side}_hip_pitch_revol_jnt"] = -0.25
        _cfg.init_state.joint_pos[f"{_side}_knee_pitch_revol_jnt"] = 0.5
        _cfg.init_state.joint_pos[f"{_side}_ankle_pitch_revol_jnt"] = -0.25


SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.copy()
SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG.copy()

# Provisional simulation tuning, not hardware ratings. Units are N/m and N*s/m.
# Both implementations use the same gains and retain the calibrated force/output limits.
# The README's historical 5 Hz test used the previous uniform gains, not this tuning.
# Ankle matrices use J^(-T) Kq J^(-1) at pitch=-0.25, roll=0, for Kq=20*I and Dq=I.
# Rounded values work for both legs. They are fixed gains, locally equivalent at this pose only.
for _cfg in (SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG, SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG):
    for _side in ("right", "left"):
        for _mechanism, _stiffness, _damping in (
            ("hip_pitch", 20000.0, 2000.0),
            ("knee_pitch", 100000.0, 10000.0),
            (
                "ankle",
                [[8294.43, -3207.92], [-3207.92, 8295.48]],
                [[414.7215, -160.396], [-160.396, 414.774]],
            ),
        ):
            _actuator = _cfg.actuators[f"{_side}_{_mechanism}"]
            _actuator.command_mode = "linear_position"
            _actuator.linear_stiffness = _stiffness
            _actuator.linear_damping = _damping
            _actuator.output_joint_stiffness = None
            _actuator.output_joint_damping = None


SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.copy()
SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG.copy()
SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG.copy()
SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG = (
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG.copy()
)

_DELAYED_ACTUATOR_TYPES = {
    ImplicitActuatorCfg: DelayedFrictionImplicitActuatorCfg,
    LinearFourBarRevoluteActuatorCfg: DelayedLinearFourBarRevoluteActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg: DelayedFastLinearFourBarRevoluteActuatorCfg,
    DualLinearPitchRollActuatorCfg: DelayedDualLinearPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg: DelayedFastDualLinearPitchRollActuatorCfg,
}

# Opt-in copies only: preserve the original profiles, gains, geometry, and limits.
# Delay is sampled per environment/group at reset, inclusive of both endpoints.
# 4-16 physics steps means 4-16 ms at the locomotion task's 1 ms physics step.
# Loss = Fs * tanh(v / Va) + Fd * v, using current physical-drive velocity:
# hip roll/yaw: Fs=6 N*m, Fd=0.1 N*m*s/rad, Va=0.01 rad/s;
# Type 1B hip/knee and Type 2 ankle: Fs=10 N, Fd=0.1 N*s/m, Va=0.01 m/s.
# Transmission output and display joints do not receive additional rotary friction.
for _cfg in (
    SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
):
    for _name, _actuator in _cfg.actuators.items():
        if _name == "display_joints":
            continue
        _cfg.actuators[_name] = _DELAYED_ACTUATOR_TYPES[type(_actuator)](
            **{field.name: getattr(_actuator, field.name) for field in fields(_actuator) if field.name != "class_type"},
            min_delay=4,
            max_delay=16,
            friction_model=TanhFrictionCfg(
                coulomb_effort=6.0 if _name == "hip_roll_yaw" else 10.0,
                viscous_coefficient=0.1,
                activation_velocity=0.01,
            ),
        )


# Opt-in encoder validation profiles. Existing profiles above are unchanged.
SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.copy()
SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG = SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG.copy()

for _cfg in (
    SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG,
):
    for _side in ("right", "left"):
        for _mechanism in ("hip_pitch", "knee_pitch", "ankle"):
            _actuator = _cfg.actuators[f"{_side}_{_mechanism}"]
            _actuator.feedback_mode = "drive_state"
            if _mechanism == "ankle":
                # Same provisional operating bands as the task's ankle rewards.
                # The original +/-pi/2 box contains singular/ambiguous length maps.
                _actuator.pitch_limit = [-0.8, 0.4]
                _actuator.roll_limit = [-0.5, 0.5]
                _home = [-0.25, 0.0]
                _limits = [[-0.85, 0.45], [-0.55, 0.55]]
            else:
                _home = [-0.25 if _mechanism == "hip_pitch" else 0.5]
                _limits = [[_actuator.output_joint_limit[0] - 0.03, _actuator.output_joint_limit[1] + 0.03]]
            _actuator.drive_feedback = DriveFeedbackCfg(
                initial_joint_position=_home,
                joint_position_limits=_limits,
            )
