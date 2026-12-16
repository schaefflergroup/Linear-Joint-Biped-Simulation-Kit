# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Whole-body Schaeffler biped with switched, six-DOF joint-space keyboard control."""

from isaaclab.devices.device_base import DevicesCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots import (
    SCHAEFFLER_BIPEDAL_LEG_CFG,
    SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
)
from isaaclab_parallel_transmission.teleop import Se3DualArmKeyboardCfg

from ... import mdp
from ...bipedal_leg_env_cfg import BipedalLegEnvCfg
from ...bipedal_leg_env_cfg import ObservationsCfg as LegObservationsCfg

_TRANSMISSION_NAMES = tuple(
    f"{side}_{mechanism}" for side in ("right", "left") for mechanism in ("hip_pitch", "knee_pitch", "ankle")
)


def _leg_action(side: str) -> mdp.BipedalLegSe3JointPositionActionCfg:
    return mdp.BipedalLegSe3JointPositionActionCfg(
        asset_name="robot",
        joint_names=[name for name in SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES if name.startswith(f"{side}_")],
        actuator_prefix=f"{side}_",
        # Q/E, C/V, W/S, A/D, T/G, Z/X -> hip roll/yaw/pitch, knee pitch, ankle pitch/roll.
        input_action_indices=(2, 5, 0, 1, 4, 3),
        scale=(0.1, 0.25, 0.1, 0.1, 0.25, 0.25),
    )


def _leg_telemetry(side: str) -> LegObservationsCfg.TransmissionCfg:
    group = LegObservationsCfg.TransmissionCfg()
    for term in vars(group).values():
        if isinstance(term, ObsTerm):
            term.params["actuator_name"] = f"{side}_{term.params['actuator_name']}"
    return group


def _display_sync(actuator_name: str) -> EventTerm:
    return EventTerm(
        func=mdp.sync_parallel_transmission_display_joints,
        mode="interval",
        interval_range_s=(1.0 / 60.0, 1.0 / 60.0),
        params={"actuator_name": actuator_name},
    )


@configclass
class BipedalActionsCfg:
    # This order must match the keyboard's left_arm_first=False packet layout.
    right_leg = _leg_action("right")
    left_leg = _leg_action("left")


@configclass
class BipedalObservationsCfg:
    policy = LegObservationsCfg.PolicyCfg()
    right_transmission = _leg_telemetry("right")
    left_transmission = _leg_telemetry("left")


@configclass
class BipedalEventsCfg:
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_displays = EventTerm(
        func=mdp.reset_bipedal_leg_displays, mode="reset", params={"actuator_names": _TRANSMISSION_NAMES}
    )
    sync_right_hip_displays = _display_sync("right_hip_pitch")
    sync_right_knee_displays = _display_sync("right_knee_pitch")
    sync_right_ankle_displays = _display_sync("right_ankle")
    sync_left_hip_displays = _display_sync("left_hip_pitch")
    sync_left_knee_displays = _display_sync("left_knee_pitch")
    sync_left_ankle_displays = _display_sync("left_ankle")


@configclass
class SchaefflerBipedalLegEnvCfg(BipedalLegEnvCfg):
    actions: BipedalActionsCfg = BipedalActionsCfg()
    observations: BipedalObservationsCfg = BipedalObservationsCfg()
    events: BipedalEventsCfg = BipedalEventsCfg()
    output_joint_names = SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.teleop_devices = DevicesCfg(
            devices={
                "keyboard": Se3DualArmKeyboardCfg(
                    gripper_term=False,
                    switch_arm_key="B",
                    reset_key="R",
                    left_arm_first=False,
                    pos_sensitivity=0.05,
                    rot_sensitivity=0.02,
                    sim_device=self.sim.device,
                )
            }
        )


@configclass
class SchaefflerBipedalLegEnvCfg_PLAY(SchaefflerBipedalLegEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
