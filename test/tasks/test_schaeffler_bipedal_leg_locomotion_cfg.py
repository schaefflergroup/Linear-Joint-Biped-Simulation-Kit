# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Task/manager contracts in Isaac Sim, without loading the external Schaeffler USD."""

# Load the backend before Kit so Windows uses the environment's C++ runtime.
import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import inspect
import math
import re
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv, ViewerCfg
from isaaclab.envs.ui.viewport_camera_controller import ViewportCameraController
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
    RewardManager,
    RewardTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, yaw_quat
from isaaclab.utils.string import string_to_callable
from isaaclab.utils.types import ArticulationActions
from isaaclab.utils.warp import convert_to_warp_mesh

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import rewards as velocity_rewards
from isaaclab_tasks.utils import load_cfg_from_registry

import isaaclab_parallel_transmission.actuators as actuators
from isaaclab_parallel_transmission.robots import schaeffler_bipedal_leg_locomotion as schaeffler_locomotion
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import (
    SCHAEFFLER_BIPEDAL_LEG_CFG,
    SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
)
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.agents.rsl_rl_amp_cfg import (
    SchaefflerBipedalLegAMPRunnerCfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.bipedal_leg_env import BipedalLegEnv
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.config.rotary_env_cfg import (
    SchaefflerBipedalLegAmpEnvCfg,
    SchaefflerBipedalLegFastAmpEnvCfg,
    SchaefflerBipedalLegFastFlatEnvCfg,
    SchaefflerBipedalLegFlatEnvCfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.constants import (
    DEFAULT_MOTION_FILE,
    FOOT_BODY_NAMES,
    TRANSMISSION_NAMES,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp import events as schaeffler_events
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp import rewards as schaeffler_rewards
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp import (
    terminations as schaeffler_terminations,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.actions import (
    SchaefflerJointPositionAction,
    SchaefflerJointPositionActionCfg,
    SchaefflerLinearPositionAction,
    SchaefflerLinearPositionActionCfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.observations import amp_frame
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.motion import SchaefflerMotion

_DELAYED_FRICTION_PROFILES = (
    pytest.param(
        SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG, SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG, id="output-full"
    ),
    pytest.param(
        SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG,
        SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG,
        id="output-fast",
    ),
    pytest.param(
        SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG,
        SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
        id="linear-full",
    ),
    pytest.param(
        SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG,
        SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
        id="linear-fast",
    ),
)


@pytest.mark.parametrize("suffix", ("", "-Fast", "-AMP", "-AMP-Fast"))
@pytest.mark.parametrize("play", (False, True))
def test_registrations_and_output_contract(suffix, play):
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{suffix}{'-Play' if play else ''}-v0"
    assert gym.spec(task).entry_point.endswith("bipedal_leg_env:BipedalLegEnv")
    assert ".config.rotary_env_cfg:" in gym.spec(task).kwargs["env_cfg_entry_point"]
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.validate()
    assert cfg.scene.num_envs == (1 if play else 64)
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.01)
    assert cfg.scene.robot.spawn.func is schaeffler_locomotion.spawn_schaeffler_bipedal_leg_locomotion
    assert cfg.scene.robot.spawn.usd_path.endswith("/sfl_wholebody_locomotives/robot/robot.usd")
    assert cfg.scene.robot.spawn.articulation_props.fix_root_link is False
    assert cfg.scene.robot.spawn.rigid_props.disable_gravity is False
    assert cfg.scene.robot.spawn.activate_contact_sensors
    assert cfg.actions.joint_pos.joint_names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
    assert cfg.actions.joint_pos.preserve_order
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (3.0, 6.0)
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (0.0, 0.0)
    assert cfg.commands.base_velocity.ranges.ang_vel_z == (0.0, 0.0)
    assert cfg.commands.base_velocity.rel_standing_envs == 0.0
    for group in (cfg.observations.policy, cfg.observations.critic):
        for term in (group.joint_pos, group.joint_vel):
            assert term.params["asset_cfg"].joint_names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
            assert term.params["asset_cfg"].preserve_order
    assert not cfg.observations.critic.enable_corruption
    if play:
        assert not cfg.observations.policy.enable_corruption
        assert cfg.events.reset_outputs is None
    if "Fast" in suffix:
        assert not cfg.scene.robot.auto_sync_display_joints
        assert cfg.actions.joint_pos.transmission_names == ()
        assert cfg.events.reset_displays is None
    else:
        assert cfg.scene.robot.auto_sync_display_joints
        assert cfg.actions.joint_pos.transmission_names == TRANSMISSION_NAMES
        assert cfg.events.reset_displays.params["actuator_names"] == TRANSMISSION_NAMES


@pytest.mark.parametrize(
    "task",
    sorted(
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ),
)
def test_viewer_defaults_and_play_overrides(task):
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    assert cfg.viewer.origin_type == "world"
    assert cfg.viewer.eye == (5.0, 5.0, 3.0)
    assert cfg.viewer.lookat == (0.0, 0.0, 0.0)
    if "-Play-" not in task:
        assert cfg.viewer.asset_name is None
        assert cfg.viewer.body_name is None
        return

    cfg.from_dict(
        {
            "viewer": {
                "origin_type": "asset_body",
                "asset_name": "robot",
                "body_name": "right_ankle_3_link",
                "env_index": 0,
                "eye": [-3.0, 3.0, 1.5],
                "lookat": [0.0, 0.0, 0.5],
            }
        }
    )
    assert cfg.viewer.origin_type == "asset_body"
    assert cfg.viewer.asset_name == "robot"
    assert cfg.viewer.body_name == "right_ankle_3_link"
    assert cfg.viewer.env_index == 0
    assert cfg.viewer.eye == (-3.0, 3.0, 1.5)
    assert cfg.viewer.lookat == (0.0, 0.0, 0.5)
    cfg.from_dict({"viewer": {"body_name": "left_ankle_3_link"}})
    assert cfg.viewer.body_name == "left_ankle_3_link"


@pytest.fixture
def camera_env(monkeypatch):
    class CameraAsset(SimpleNamespace):
        body_names = Articulation.body_names

    asset = CameraAsset()
    asset.is_initialized = True
    asset.root_physx_view = SimpleNamespace(shared_metatype=SimpleNamespace(link_names=["right_ankle_3_link"]))
    asset.find_bodies = Mock(return_value=([0], ["right_ankle_3_link"]))
    asset.data = SimpleNamespace(root_pos_w=torch.ones(1, 3), body_pos_w=torch.ones(1, 1, 3))
    stream = Mock()
    stream.subscriptions = []

    def subscribe(callback):
        subscription = Mock()
        stream.subscriptions.append(subscription)
        return subscription

    stream.create_subscription_to_pop.side_effect = subscribe
    monkeypatch.setattr(
        "omni.kit.app.get_app_interface",
        lambda: SimpleNamespace(get_post_update_event_stream=lambda: stream),
    )

    def parent_init(env, cfg, **kwargs):
        env.cfg, env._is_closed = cfg, False
        env.scene = {"robot": asset}
        env.sim = Mock()
        env.sim.is_stopped.return_value = False
        env.viewport_camera_controller = ViewportCameraController(env, cfg.viewer)

    def parent_close(env):
        if not env._is_closed:
            del env.scene
            del env.viewport_camera_controller
            env._is_closed = True

    monkeypatch.setattr(ManagerBasedRLEnv, "__init__", parent_init)
    monkeypatch.setattr(ManagerBasedRLEnv, "close", parent_close)
    cfg = SimpleNamespace(
        viewer=ViewerCfg(origin_type="asset_body", asset_name="robot", body_name="right_ankle_3_link"),
        observations=SimpleNamespace(),
    )
    env = BipedalLegEnv(cfg)
    yield env, asset, stream
    env.close()


def test_follow_camera_replaces_upstream_subscription(camera_env):
    env, _, stream = camera_env
    assert len(stream.subscriptions) == 2
    original, current = stream.subscriptions
    original.unsubscribe.assert_called_once()
    assert env.viewport_camera_controller._viewport_camera_update_handle is current
    current.unsubscribe.assert_not_called()


@pytest.mark.parametrize("origin_type", ("asset_body", "asset_root"))
def test_follow_camera_skips_invalid_physics_and_resumes(camera_env, origin_type):
    env, asset, stream = camera_env
    env.viewport_camera_controller.cfg.origin_type = origin_type
    callback = stream.create_subscription_to_pop.call_args.args[0]
    callback(None)
    env.sim.set_camera_view.assert_called_once()

    physics_view = asset.root_physx_view
    env.sim.is_stopped.return_value = True
    callback(None)
    env.sim.set_camera_view.assert_called_once()
    asset.is_initialized = False
    asset.root_physx_view = None
    callback(None)
    env.sim.set_camera_view.assert_called_once()

    # The timeline can restart before the asset has finished initialization.
    env.sim.is_stopped.return_value = False
    callback(None)
    env.sim.set_camera_view.assert_called_once()
    asset.root_physx_view = physics_view
    asset.is_initialized = True
    callback(None)
    assert env.sim.set_camera_view.call_count == 2


def test_follow_camera_close_unsubscribes_before_scene_teardown(camera_env):
    env, asset, stream = camera_env
    camera = env.viewport_camera_controller
    subscription = camera._viewport_camera_update_handle
    callback = stream.create_subscription_to_pop.call_args.args[0]

    def unsubscribe():
        assert env.scene["robot"] is asset

    subscription.unsubscribe.side_effect = unsubscribe
    env.close()
    subscription.unsubscribe.assert_called_once()
    assert camera._viewport_camera_update_handle is None
    # A callback already queued by Kit must not touch the deleted scene.
    callback(None)
    env.close()
    subscription.unsubscribe.assert_called_once()


def test_follow_camera_does_not_hide_invalid_link_names(camera_env):
    env, _, stream = camera_env
    env.viewport_camera_controller.cfg.body_name = "missing_ankle"
    callback = stream.create_subscription_to_pop.call_args.args[0]
    with pytest.raises(ValueError, match="missing_ankle.*not a body"):
        callback(None)


def test_headless_environment_does_not_create_camera_controller(monkeypatch):
    def parent_init(env, cfg, **kwargs):
        env._is_closed = True
        env.viewport_camera_controller = None

    monkeypatch.setattr(ManagerBasedRLEnv, "__init__", parent_init)
    env = BipedalLegEnv(SimpleNamespace(observations=SimpleNamespace()))
    assert env.viewport_camera_controller is None
    env.close()


def test_all_schaeffler_variants_register_task_local_motion_replay():
    from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.replay import replay_motion

    tasks = [
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ]
    assert len(tasks) == 72
    for task in tasks:
        assert string_to_callable(gym.spec(task).kwargs["replay_entry_point"]) is replay_motion
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        assert cfg.scene.robot.init_state.pos == (0.0, 0.0, 1.13)
        assert cfg.rewards.feet_slide.params["spin_radius"] == 0.1
        assert cfg.rewards.feet_slide.weight == -0.25
        clearance = cfg.events.reset_foot_clearance
        assert clearance.func is schaeffler_events.ResetRootHeightForFootClearance
        assert clearance.mode == "reset"
        assert clearance.params["min_clearance"] == 0.005
        assert clearance.params["max_lift"] == 0.1
        reset_names = [
            field.name
            for field in fields(cfg.events)
            if getattr(cfg.events, field.name) is not None and getattr(cfg.events, field.name).mode == "reset"
        ]
        assert reset_names[-1] == "reset_foot_clearance"
        reference = cfg.events.reset_reference
        if "-Play-" in task:
            assert reference is None
        else:
            assert reference.func is schaeffler_events.ResetFromMotion
            assert reference.params["reference_probability"] == 0.5
            assert reference.params["motion_file"] == DEFAULT_MOTION_FILE
            assert reference.params["asset_cfg"].joint_names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
            assert reset_names.index("reset_outputs") < reset_names.index("reset_reference")
            if "reset_displays" in reset_names:
                assert reset_names.index("reset_reference") < reset_names.index("reset_displays")
    assert SchaefflerBipedalLegAMPRunnerCfg().algorithm.amp_cfg.motion_file == DEFAULT_MOTION_FILE
    assert Path(DEFAULT_MOTION_FILE).is_file()


def test_robot_profiles_share_calibration_and_do_not_mutate_showcase():
    full, fast = SchaefflerBipedalLegFlatEnvCfg(), SchaefflerBipedalLegFastFlatEnvCfg()
    assert SCHAEFFLER_BIPEDAL_LEG_CFG.spawn.rigid_props.disable_gravity is True
    assert SCHAEFFLER_BIPEDAL_LEG_CFG.spawn.articulation_props.fix_root_link is None
    assert SCHAEFFLER_BIPEDAL_LEG_CFG.spawn.usd_path.endswith("/sfl_wholebody_closed_chain_model/robot/robot.usd")
    assert SCHAEFFLER_BIPEDAL_LEG_CFG.init_state.joint_pos == {".*": 0.0}
    assert full.scene.robot.spawn.usd_path == fast.scene.robot.spawn.usd_path
    assert (
        full.scene.robot.spawn.func
        is fast.scene.robot.spawn.func
        is schaeffler_locomotion.spawn_schaeffler_bipedal_leg_locomotion
    )
    assert SCHAEFFLER_BIPEDAL_LEG_CFG.spawn.func is sim_utils.spawn_from_usd
    for name, actuator in full.scene.robot.actuators.items():
        expected = SCHAEFFLER_BIPEDAL_LEG_CFG.actuators[name].to_dict()
        assert expected["velocity_limit_sim"] == (10.0 if name == "display_joints" else None)
        expected["velocity_limit_sim"] = actuator.velocity_limit_sim
        if name == "hip_roll_yaw":
            assert expected["stiffness"] is None and expected["damping"] is None
            expected.update(stiffness=200.0, damping=20.0)
        elif name.endswith("_ankle"):
            assert expected["output_joint_stiffness"] == [20.0, 20.0]
            assert expected["output_joint_damping"] == [1.0, 1.0]
        assert actuator.to_dict() == expected
        for field in fields(fast.scene.robot.actuators[name]):
            if field.name != "class_type":
                assert getattr(fast.scene.robot.actuators[name], field.name) == getattr(actuator, field.name)
    assert full.scene.robot.init_state.to_dict() == fast.scene.robot.init_state.to_dict()
    full.scene.robot.init_state.joint_pos["right_knee_pitch_revol_jnt"] = 1.0
    assert SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.init_state.joint_pos["right_knee_pitch_revol_jnt"] == 0.5


def test_local_mdp_uses_running_rewards_and_output_joint_selection():
    cfg = SchaefflerBipedalLegFlatEnvCfg()
    weights = {
        "track_linear_velocity": 2.0,
        "track_angular_velocity": 0.5,
        "base_orientation": 1.0,
        "base_height": 0.4,
        "feet_orientation": -0.25,
        "leg_joint_position": 0.3,
        "feet_air_time": 10.0,
        "feet_stumble": -1.0,
        "joint_limits": -10.0,
        "ankle_pitch_range": -2.0,
        "ankle_roll_range": -2.0,
        "feet_slide": -0.25,
        "joint_velocity": -1.0e-5,
        "joint_acceleration": -1.25e-8,
        "action_rate": -0.06,
        "action_smoothness": -0.04,
        "torques": -1.0e-6,
        "termination": -200.0,
    }
    actual = {field.name: getattr(cfg.rewards, field.name).weight for field in fields(cfg.rewards)}
    assert {name: weight for name, weight in actual.items() if weight != 0.0} == weights
    assert set(actual) - set(weights) == {
        "feet_air_time_similarity",
        "feet_contact_legacy",
        "feet_regulation",
        "feet_landing_velocity",
        "feet_z_velocity",
        "foot_sound_suppression",
        "energy_cost",
        "energy_cost_curriculum",
        "action_rate_raw",
        "action_smoothness_raw",
        "stand_still",
        "feet_slide_alias",
        "vertical_velocity",
        "angular_velocity_xy",
        "orientation",
        "feet_position",
        "feet_distance",
        "knee_distance",
        "feet_contact",
        "feet_air_time_dense",
        "base_motion_direction",
        "track_com_linear_velocity",
        "track_com_yaw_rate",
    }
    assert cfg.rewards.track_linear_velocity.func is schaeffler_rewards.track_lin_vel_xy_yaw_frame_exp_with_curriculum
    assert cfg.rewards.track_angular_velocity.func is schaeffler_rewards.track_ang_vel_z_world_exp
    assert cfg.rewards.feet_air_time.func is schaeffler_rewards.feet_air_time
    assert cfg.rewards.feet_slide.func is schaeffler_rewards.feet_slide
    assert cfg.rewards.action_smoothness.func is schaeffler_rewards.ActionSmoothnessWithCurriculum
    assert cfg.rewards.action_smoothness_raw.func is schaeffler_rewards.ActionSmoothness
    assert cfg.rewards.foot_sound_suppression.func is schaeffler_rewards.FootSoundSuppression
    assert cfg.rewards.base_height.params == {"target_height": 1.15, "tolerance": 0.1}
    assert cfg.rewards.base_orientation.params == {"roll_tolerance": 0.15, "pitch_tolerance": 0.4}
    assert cfg.rewards.feet_orientation.func is schaeffler_rewards.feet_orientation_in_contact
    assert cfg.rewards.feet_air_time.params["threshold"] == 0.2
    assert cfg.rewards.feet_air_time.params["max_air_time"] == 0.4
    assert cfg.rewards.feet_air_time_dense.params["threshold"] == 0.25
    for name in (
        "torques",
        "joint_velocity",
        "joint_acceleration",
        "joint_limits",
        "energy_cost",
        "energy_cost_curriculum",
    ):
        selection = getattr(cfg.rewards, name).params["asset_cfg"]
        assert selection.joint_names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
        assert selection.preserve_order
    assert cfg.events.reset_displays.func is schaeffler_events.reset_bipedal_leg_displays
    assert cfg.events.reset_displays.params["actuator_names"] == TRANSMISSION_NAMES


@pytest.mark.parametrize(
    "task",
    sorted(
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ),
)
def test_base_motion_direction_is_optional_and_configurable_across_profiles(task):
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    term = cfg.rewards.base_motion_direction
    assert term.func is schaeffler_rewards.BaseMotionDirection
    assert term.weight == 0.0
    assert term.params == {"command_name": "base_velocity", "window_s": 0.6, "angle_std": 0.15, "min_speed": 0.2}
    observations = cfg.observations.to_dict()
    cfg.from_dict({"rewards": {"base_motion_direction": {"weight": 0.5, "params": {"window_s": 0.2}}}})
    assert cfg.rewards.base_motion_direction.weight == 0.5
    assert cfg.rewards.base_motion_direction.params["window_s"] == 0.2
    assert cfg.rewards.track_linear_velocity.weight == 2.0
    assert cfg.rewards.track_angular_velocity.weight == 0.5
    assert cfg.observations.to_dict() == observations
    cfg.validate()


@pytest.mark.parametrize(
    "task",
    sorted(
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ),
)
def test_com_tracking_rewards_are_separate_opt_in_terms_across_profiles(task):
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    observations = cfg.observations.to_dict()
    for name, class_type in (
        ("track_com_linear_velocity", schaeffler_rewards.TrackComLinearVelocity),
        ("track_com_yaw_rate", schaeffler_rewards.TrackComYawRate),
    ):
        term = getattr(cfg.rewards, name)
        assert term.func is class_type and term.weight == 0.0
        assert term.params["window_s"] == 0.6
        cfg.from_dict({"rewards": {name: {"weight": 0.5}}})
        assert getattr(cfg.rewards, name).weight == 0.5
    assert cfg.rewards.base_motion_direction.weight == 0.0
    assert cfg.rewards.track_linear_velocity.weight == 2.0
    assert cfg.rewards.track_angular_velocity.weight == 0.5
    expected_sigma = 2.0 if "-Play-" in task else 0.1
    assert cfg.rewards.track_com_linear_velocity.params["sigma"] == expected_sigma
    assert cfg.observations.to_dict() == observations
    cfg.validate()


@pytest.mark.parametrize(
    "task",
    sorted(
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ),
)
def test_ankle_operating_range_penalties_select_both_outputs_in_all_profiles(task):
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    for axis, lower, upper in (("pitch", -0.8, 0.4), ("roll", -0.5, 0.5)):
        term = getattr(cfg.rewards, f"ankle_{axis}_range")
        assert term.func is schaeffler_rewards.joint_pos_range_l2
        assert term.weight == -2.0
        assert term.params["lower"] == lower and term.params["upper"] == upper
        selection = term.params["asset_cfg"]
        assert selection.name == "robot" and selection.preserve_order
        assert selection.joint_names == [f"{side}_ankle_{axis}_revol_jnt" for side in ("right", "left")]
        assert set(selection.joint_names) <= set(SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES)
    assert cfg.rewards.feet_orientation.func is schaeffler_rewards.feet_orientation_in_contact
    assert cfg.rewards.feet_air_time_similarity.weight == 0.0


@pytest.fixture
def reward_env():
    asset = SimpleNamespace(
        data=SimpleNamespace(
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.70710678, 0.0, 0.0, 0.70710678], [0.5, 0.5, 0.5, 0.5]]),
            root_lin_vel_w=torch.tensor([[0.7, 0.1, 0.05], [0.0, 0.5, 0.1], [0.2, 0.3, 0.4]]),
            root_ang_vel_w=torch.tensor([[0.1, 0.2, 0.3], [0.0, 0.0, 0.1], [0.0, 0.0, 0.5]]),
            body_lin_vel_w=torch.arange(36.0).reshape(3, 4, 3) / 100.0,
            body_ang_vel_w=torch.zeros(3, 4, 3),
            root_pos_w=torch.tensor([[0.0, 0.0, 1.11], [0.0, 0.0, 3.11], [0.0, 0.0, 1.0]]),
            body_pos_w=torch.zeros(3, 4, 3),
            body_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, 4, 4).clone(),
            joint_pos=torch.tensor([[999.0, 0.2, -0.3, 999.0]]).repeat(3, 1),
            default_joint_pos=torch.zeros(3, 4),
            joint_vel=torch.tensor([[999.0, 2.0, -3.0, 999.0]]).repeat(3, 1),
            applied_torque=torch.tensor([[999.0, -4.0, 5.0, 999.0]]).repeat(3, 1),
        )
    )
    forces = torch.zeros(3, 2, 4, 3)
    forces[0, 0, 3, 2] = 5.0  # Contact in a previous sensor sample still counts.
    forces[1, 1, 1, 0] = 3.0
    sensor = SimpleNamespace(
        data=SimpleNamespace(
            last_air_time=torch.tensor([[0.2, 0.9, 0.1, 0.7], [0.2, 0.6, 0.1, 0.8], [0.2, 0.5, 0.1, 0.8]]),
            net_forces_w_history=forces,
            net_forces_w=forces[:, 0].clone(),
            current_air_time=torch.zeros(3, 4),
            current_contact_time=torch.zeros(3, 4),
        ),
        compute_first_contact=Mock(
            return_value=torch.tensor(
                [[True, False, True, True], [False, True, False, True], [False, False, False, False]]
            )
        ),
    )
    scene = MagicMock(sensors={"contact_forces": sensor})
    scene.__getitem__.return_value = asset
    scene.env_origins = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    return SimpleNamespace(
        scene=scene,
        step_dt=0.01,
        common_step_counter=0,
        extras={},
        num_envs=3,
        device="cpu",
        action_manager=SimpleNamespace(action=torch.zeros(3, 2), prev_action=torch.zeros(3, 2)),
        command_manager=SimpleNamespace(
            get_command=Mock(return_value=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.5]]))
        ),
    )


@pytest.fixture
def motion_direction_case(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    data.root_com_pos_w = data.root_pos_w.clone()
    data.root_link_pos_w = data.root_com_pos_w
    data.root_link_quat_w = data.root_quat_w.clone()
    data.body_com_pos_b = torch.zeros(env.num_envs, 1, 3)
    data.heading_w = torch.zeros(env.num_envs)
    env.command_manager.get_command.return_value[:] = torch.tensor([3.0, 0.0, 0.0])
    params = {"command_name": "base_velocity", "window_s": 0.03, "angle_std": 0.2, "min_speed": 0.2}
    cfg = RewardTermCfg(func=schaeffler_rewards.BaseMotionDirection, weight=0.5, params=params)
    return env, cfg.func(cfg, env), params


def _step_motion_direction(case, velocity):
    env, term, params = case
    env.scene["robot"].data.root_com_pos_w += torch.as_tensor(velocity) * env.step_dt
    env.common_step_counter += 1
    return term(env, **params)


@pytest.mark.parametrize("name", ("base_motion_direction", "track_com_linear_velocity", "track_com_yaw_rate"))
@pytest.mark.parametrize("env_ids", (None, [0, 2]))
def test_com_history_reset_uses_current_link_pose_and_rotated_local_com(motion_direction_case, name, env_ids):
    env, _, _ = motion_direction_case
    cfg = getattr(SchaefflerBipedalLegFlatEnvCfg().rewards, name)
    term = cfg.func(cfg, env)
    data = env.scene["robot"].data
    cached_com = data.root_com_pos_w.clone()
    untouched = term._position_history[:, 1].clone()
    data.root_link_pos_w = cached_com + torch.tensor([3.0, 4.0, 5.0])
    data.root_link_quat_w = quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), torch.full((3,), math.pi / 2))
    data.body_com_pos_b[:] = torch.tensor([0.1, 0.2, 0.3])
    term.reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    # A quarter-turn about Z takes local (0.1, 0.2, 0.3) to (-0.2, 0.1, 0.3).
    expected = data.root_link_pos_w[ids, :2] + torch.tensor([-0.2, 0.1])
    torch.testing.assert_close(term._position_history[:, ids], expected.expand_as(term._position_history[:, ids]))
    torch.testing.assert_close(data.root_com_pos_w, cached_com)
    if env_ids is not None:
        torch.testing.assert_close(term._position_history[:, 1], untouched)


def test_base_motion_direction_ignores_pelvis_rotation_and_link_origin(motion_direction_case):
    env, term, params = motion_direction_case
    data = env.scene["robot"].data
    for step in range(1, 10):
        data.heading_w[:] = 0.3 * math.sin(step)
        data.root_quat_w = quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), data.heading_w)
        data.root_pos_w += torch.tensor([10.0, -20.0, 30.0])
        actual = _step_motion_direction(motion_direction_case, [3.0, 0.0, 4.0])
        torch.testing.assert_close(actual, torch.full((3,), float(step >= 3)))
        torch.testing.assert_close(term(env, **params), actual)  # No second history update in the same step.


def test_base_motion_direction_detects_drift_even_when_pelvis_follows(motion_direction_case):
    env, _, _ = motion_direction_case
    headings = torch.tensor([0.0, 0.2, -0.2])
    velocity = torch.stack((3.0 * headings.cos(), 3.0 * headings.sin(), torch.zeros(3)), dim=1)
    env.scene["robot"].data.heading_w[:] = headings
    for _ in range(3):
        actual = _step_motion_direction(motion_direction_case, velocity)
    torch.testing.assert_close(actual, torch.exp(torch.tensor([0.0, -1.0, -1.0])))
    # Resampling forward speed must not adopt the current pelvis heading as a new reference.
    env.command_manager.get_command.return_value[:, 0] = 6.0
    torch.testing.assert_close(_step_motion_direction(motion_direction_case, velocity), actual)


def test_base_motion_direction_averages_cyclic_lateral_motion(motion_direction_case):
    for step, lateral_speed in enumerate((2.0, -4.0, 2.0) * 3, start=1):
        actual = _step_motion_direction(motion_direction_case, [3.0, lateral_speed, 0.0])
        torch.testing.assert_close(actual, torch.full((3,), float(step >= 3)))


def test_base_motion_direction_default_window_allows_stride_scale_body_oscillation(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.base_motion_direction
    term = cfg.func(cfg, env)
    data = env.scene["robot"].data
    start = data.root_com_pos_w.clone()
    cycle_steps = 60  # A 0.6 s stride at the task's 100 Hz control rate.
    for step in range(1, 2 * cycle_steps + 1):
        phase = 2.0 * math.pi * step / cycle_steps
        data.root_com_pos_w[:] = start + torch.tensor(
            [3.0 * step * env.step_dt, 0.04 * math.sin(phase), 0.03 * math.sin(phase)]
        )
        data.heading_w[:] = 0.2 * math.sin(phase)
        data.root_quat_w = quat_from_euler_xyz(
            torch.full((3,), 0.1 * math.sin(phase)), torch.full((3,), 0.3 * math.cos(phase)), data.heading_w
        )
        env.common_step_counter += 1
        actual = term(env, **cfg.params)
        torch.testing.assert_close(actual, torch.full((3,), float(step >= cycle_steps)))


@pytest.mark.parametrize("yaw_change", (-0.3, 0.3))
def test_base_motion_direction_integrates_commanded_turn_without_following_pelvis(motion_direction_case, yaw_change):
    env, term, params = motion_direction_case
    commands = env.command_manager.get_command.return_value
    for _ in range(3):
        _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    turn_steps = 20
    commands[0, 2] = yaw_change / (turn_steps * env.step_dt)
    for step in range(turn_steps):
        env.scene["robot"].data.heading_w[0] = 0.5 * math.sin(step)
        actual = _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
        torch.testing.assert_close(actual, torch.tensor([0.0, 1.0, 1.0]))
        torch.testing.assert_close(term(env, **params), actual)
    torch.testing.assert_close(term._reference_heading, torch.tensor([yaw_change, 0.0, 0.0]))
    commands[0, 2] = 0.0
    velocity = [
        [3.0 * math.cos(yaw_change), 3.0 * math.sin(yaw_change), 0.0],
        [3.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ]
    for step in range(1, 4):
        actual = _step_motion_direction(motion_direction_case, velocity)
        torch.testing.assert_close(actual, torch.tensor([float(step >= 3), 1.0, 1.0]))
    # Returning to the episode's original heading is now a direction error.
    for _ in range(3):
        actual = _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    expected = torch.tensor([math.exp(-((yaw_change / params["angle_std"]) ** 2)), 1.0, 1.0])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("command", ([0.0, 0.0, 0.0], [3.0, 0.2, 0.0], [-3.0, 0.0, 0.0]))
def test_base_motion_direction_requires_a_fresh_straight_window_after_other_commands(motion_direction_case, command):
    env, term, _ = motion_direction_case
    for _ in range(3):
        _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    commands = env.command_manager.get_command.return_value
    commands[0] = torch.tensor(command)
    actual = _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    torch.testing.assert_close(actual, torch.tensor([0.0, 1.0, 1.0]))
    assert term._sample_count[0] == 0
    commands[0] = torch.tensor([3.0, 0.0, 0.0])
    for step in range(1, 4):
        actual = _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
        torch.testing.assert_close(actual, torch.tensor([float(step >= 3), 1.0, 1.0]))


@pytest.mark.parametrize("mode", ("backward_motion", "standing", "slow_command", "turning", "lateral", "reverse"))
def test_base_motion_direction_gates_unscored_moving_commands(motion_direction_case, mode):
    env, _, _ = motion_direction_case
    velocity = [3.0, 0.0, 0.0]
    if mode == "backward_motion":
        velocity[0] = -3.0
    else:
        commands = {
            "standing": [0.0, 0.0, 0.0],
            "slow_command": [0.1, 0.0, 0.0],
            "turning": [3.0, 0.0, 0.2],
            "lateral": [3.0, 0.2, 0.0],
            "reverse": [-3.0, 0.0, 0.0],
        }
        env.command_manager.get_command.return_value[:] = torch.tensor(commands[mode])
    for _ in range(4):
        actual = _step_motion_direction(motion_direction_case, velocity)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, torch.zeros(3))


@pytest.mark.parametrize("speed", (0.0, 0.1))
@pytest.mark.parametrize("forward_command", (0.0, 0.1, 3.0))
def test_base_motion_direction_falls_back_to_measured_heading(motion_direction_case, speed, forward_command):
    env, term, params = motion_direction_case
    data = env.scene["robot"].data
    data.heading_w[:] = torch.tensor([-math.pi + 0.05, 0.3, math.pi - 0.05])
    term.reset()
    reference = term._reference_heading.clone()
    data.heading_w += torch.tensor([-0.2, 0.0, 0.2])
    env.command_manager.get_command.return_value[:, 0] = forward_command
    for _ in range(8):
        actual = _step_motion_direction(motion_direction_case, [speed, 0.0, 0.0])
        torch.testing.assert_close(actual, torch.exp(torch.tensor([-1.0, 0.0, -1.0])))
        torch.testing.assert_close(term(env, **params), actual)
        torch.testing.assert_close(term._reference_heading, reference)


@pytest.mark.parametrize("follows_command", (False, True))
def test_base_motion_direction_scores_measured_in_place_turns(motion_direction_case, follows_command):
    env, term, params = motion_direction_case
    data = env.scene["robot"].data
    start_heading = torch.tensor([-math.pi + 0.02, 0.3, math.pi - 0.02])
    data.heading_w[:] = start_heading
    term.reset()
    yaw_rate = torch.tensor([-1.0, 0.0, 1.0])
    commands = env.command_manager.get_command.return_value
    commands[:, :2] = 0.0
    commands[:, 2] = yaw_rate
    for step in range(1, 16):
        yaw_change = yaw_rate * step * env.step_dt
        if follows_command:
            data.heading_w[:] = start_heading + yaw_change
        actual = _step_motion_direction(motion_direction_case, [0.0, 0.0, 0.0])
        expected = torch.ones(3) if follows_command else torch.exp(-(yaw_change / params["angle_std"]).square())
        torch.testing.assert_close(actual, expected, atol=2.0e-5, rtol=0.0)


def test_base_motion_direction_switches_between_body_and_com_feedback(motion_direction_case):
    env, _, _ = motion_direction_case
    env.scene["robot"].data.heading_w[:] = 0.4
    for speed in (0.0, 3.0, 0.0, 3.0):
        for _ in range(4):
            actual = _step_motion_direction(motion_direction_case, [speed, 0.0, 0.0])
        expected = 1.0 if speed else math.exp(-4.0)
        torch.testing.assert_close(actual, torch.full((3,), expected))


@pytest.mark.parametrize("yaw", (-math.pi + 0.02, math.pi - 0.02, 1.2))
def test_base_motion_direction_is_world_frame_invariant_and_wraps_angles(motion_direction_case, yaw):
    env, term, _ = motion_direction_case
    data = env.scene["robot"].data
    data.root_com_pos_w += torch.tensor([[0.0, 0.0, 0.0], [10.0, -20.0, 5.0], [-20.0, 10.0, 2.0]])
    data.heading_w[:] = yaw
    term.reset()
    velocity = [3.0 * math.cos(yaw + 0.1), 3.0 * math.sin(yaw + 0.1), 0.0]
    for _ in range(3):
        actual = _step_motion_direction(motion_direction_case, velocity)
    # Float32 positions lose some displacement precision far from the world origin.
    torch.testing.assert_close(actual, torch.full((3,), math.exp(-0.25)), atol=2.0e-4, rtol=0.0)


def test_base_motion_direction_does_not_reward_returning_to_a_path(motion_direction_case):
    env, _, _ = motion_direction_case
    for _ in range(3):
        _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    env.scene["robot"].data.root_com_pos_w[:, 1] += 1.0
    # Once the displacement window has passed, a parallel offset has no cost.
    for _ in range(4):
        actual = _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    torch.testing.assert_close(actual, torch.ones(3))


def test_base_motion_direction_partial_reset_preserves_other_histories(motion_direction_case):
    env, term, params = motion_direction_case
    for _ in range(3):
        previous = _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    data = env.scene["robot"].data
    data.root_com_pos_w[1] = torch.tensor([10.0, 20.0, 1.0])
    data.heading_w[1] = math.pi / 2
    term.reset(torch.tensor([1]))
    torch.testing.assert_close(term._history_count, torch.tensor([3, 0, 3]))
    torch.testing.assert_close(term(env, **params), torch.tensor([1.0, 0.0, 1.0]))
    torch.testing.assert_close(previous, torch.ones(3))  # Reset must not mutate a returned reward.
    velocity = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 0.0, 0.0]]
    for step in range(1, 4):
        actual = _step_motion_direction(motion_direction_case, velocity)
        torch.testing.assert_close(actual, torch.tensor([1.0, float(step >= 3), 1.0]))


def test_base_motion_direction_rewarms_after_skipped_calls_without_reanchoring(motion_direction_case):
    env, term, params = motion_direction_case
    for _ in range(3):
        _step_motion_direction(motion_direction_case, [3.0, 0.0, 0.0])
    # The reward manager does not call terms while their weight is zero.
    env.common_step_counter += 50
    env.scene["robot"].data.root_com_pos_w += 100.0
    env.scene["robot"].data.heading_w[:] = 0.2
    torch.testing.assert_close(term(env, **params), torch.zeros(3))
    assert (term._history_count == 0).all()
    for step in range(1, 4):
        actual = _step_motion_direction(motion_direction_case, [3.0 * math.cos(0.2), 3.0 * math.sin(0.2), 0.0])
        expected = math.exp(-1.0) if step >= 3 else 0.0
        torch.testing.assert_close(actual, torch.full((3,), expected), atol=5.0e-4, rtol=0.0)


@pytest.mark.parametrize("window_s, steps", ((0.005, 1), (0.02, 2), (0.025, 3)))
def test_base_motion_direction_rounds_window_up_to_control_steps(motion_direction_case, window_s, steps):
    env, _, params = motion_direction_case
    params = {**params, "window_s": window_s}
    cfg = RewardTermCfg(func=schaeffler_rewards.BaseMotionDirection, weight=0.5, params=params)
    case = (env, cfg.func(cfg, env), params)
    for step in range(1, steps + 1):
        actual = _step_motion_direction(case, [3.0, 0.0, 0.0])
        torch.testing.assert_close(actual, torch.full((3,), float(step >= steps)))


@pytest.mark.parametrize("parameter", ("window_s", "angle_std", "min_speed"))
@pytest.mark.parametrize("value", (0.0, -0.1, float("nan"), float("inf")))
def test_base_motion_direction_rejects_invalid_parameters(motion_direction_case, parameter, value):
    env, _, params = motion_direction_case
    cfg = RewardTermCfg(func=schaeffler_rewards.BaseMotionDirection, weight=0.5, params={**params, parameter: value})
    with pytest.raises(ValueError, match=parameter):
        cfg.func(cfg, env)


@pytest.mark.parametrize("weight", (0.0, 0.5, 1.0))
def test_base_motion_direction_uses_standard_reward_weight_timestep_and_logging(motion_direction_case, weight):
    env, _, params = motion_direction_case
    env.sim = Mock()
    env.sim.is_playing.return_value = True
    env.max_episode_length_s = 20.0
    manager = RewardManager(
        {
            "base_motion_direction": RewardTermCfg(
                func=schaeffler_rewards.BaseMotionDirection, weight=weight, params=params
            )
        },
        env,
    )
    for step in range(1, 4):
        env.scene["robot"].data.root_com_pos_w[:, 0] += 3.0 * env.step_dt
        env.common_step_counter += 1
        actual = manager.compute(env.step_dt)
        expected = weight * env.step_dt if step >= 3 else 0.0
        torch.testing.assert_close(actual, torch.full((3,), expected))
    log = manager.reset([0, 1])
    assert log["Episode_Reward/base_motion_direction"] == pytest.approx(weight * env.step_dt / 20.0)


@pytest.fixture(params=("linear", "yaw"))
def com_tracking_case(request, motion_direction_case):
    env, _, _ = motion_direction_case
    rewards = SchaefflerBipedalLegFlatEnvCfg().rewards
    cfg = rewards.track_com_linear_velocity if request.param == "linear" else rewards.track_com_yaw_rate
    cfg.params["window_s"] = 0.03
    if request.param == "linear":
        cfg.params.update(sigma=2.0, final_sigma=2.0, warmup_steps=0, ramp_steps=1)
    return env, cfg.func(cfg, env), cfg.params


def test_com_tracking_averages_body_oscillation_without_reading_pelvis_velocity(com_tracking_case):
    env, term, params = com_tracking_case
    data = env.scene["robot"].data
    data.root_lin_vel_w.fill_(999.0)  # The measured signal must come from COM displacement.
    data.root_ang_vel_w.fill_(999.0)
    for step, lateral_speed in enumerate((2.0, -4.0, 2.0) * 4, start=1):
        data.heading_w[:] = 0.3 * math.sin(step)
        data.root_quat_w = quat_from_euler_xyz(
            torch.full((3,), 0.1 * math.cos(step)), torch.full((3,), 0.3 * math.sin(step)), data.heading_w
        )
        actual = _step_motion_direction(com_tracking_case, [3.0, lateral_speed, 4.0])
        assert torch.isfinite(actual).all() and ((actual >= 0.0) & (actual <= 1.0)).all()
        if step >= term._history_steps:
            torch.testing.assert_close(actual, torch.ones(3))
        torch.testing.assert_close(term(env, **params), actual)


def test_com_tracking_matches_both_commanded_turn_directions(com_tracking_case):
    env, term, params = com_tracking_case
    data = env.scene["robot"].data
    initial = data.root_com_pos_w.clone()
    yaw_rate = torch.tensor([-1.0, 0.0, 1.0])
    commands = env.command_manager.get_command.return_value
    commands[:, 2] = yaw_rate
    divisor = torch.where(yaw_rate == 0.0, 1.0, yaw_rate)
    for step in range(1, 31):
        time_s = step * env.step_dt
        angle = yaw_rate * time_s
        data.root_com_pos_w[:, 0] = initial[:, 0] + torch.where(
            yaw_rate == 0.0, 3.0 * time_s, 3.0 * angle.sin() / divisor
        )
        data.root_com_pos_w[:, 1] = initial[:, 1] + 3.0 * (1.0 - angle.cos()) / divisor
        data.heading_w[:] = -0.4 * math.sin(step)  # Deliberately unrelated to course.
        env.common_step_counter += 1
        actual = term(env, **params)
        if step >= term._history_steps:
            torch.testing.assert_close(actual, torch.ones(3), atol=1.0e-4, rtol=0.0)


def test_com_yaw_rate_detects_uncommanded_curvature(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_yaw_rate
    cfg.params["window_s"] = 0.1
    term = cfg.func(cfg, env)
    position = env.scene["robot"].data.root_com_pos_w
    start = position.clone()
    for step in range(1, 31):
        angle = step * env.step_dt  # Actual course turns at 1 rad/s; command remains zero yaw.
        position[:, 0] = start[:, 0] + 3.0 * math.sin(angle)
        position[:, 1] = start[:, 1] + 3.0 * (1.0 - math.cos(angle))
        env.common_step_counter += 1
        actual = term(env, **cfg.params)
        expected = math.exp(-5.0) if step >= 20 else 0.0
        torch.testing.assert_close(actual, torch.full((3,), expected), atol=1.0e-5, rtol=1.0e-3)


def test_com_linear_velocity_matches_speed_transitions_without_position_following(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_linear_velocity
    cfg.params.update(window_s=0.03, sigma=2.0, final_sigma=2.0)
    case = (env, cfg.func(cfg, env), cfg.params)
    for speed in (3.0, 3.0, 3.0, 6.0, 6.0, 6.0, 0.0, 0.0, 0.0):
        env.command_manager.get_command.return_value[:, 0] = speed
        torch.testing.assert_close(_step_motion_direction(case, [speed, 0.0, 0.0]), torch.ones(3))
    env.scene["robot"].data.root_com_pos_w[:, 1] += 10.0
    # Observe the jump first, then advance a full window beyond it.
    assert (_step_motion_direction(case, [0.0, 0.0, 0.0]) < 1.0).all()
    for _ in range(3):
        actual = _step_motion_direction(case, [0.0, 0.0, 0.0])
    torch.testing.assert_close(actual, torch.ones(3))


def test_com_linear_velocity_standing_score_is_invariant_to_world_rotation(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_linear_velocity
    cfg.params.update(window_s=0.03, sigma=2.0, final_sigma=2.0)
    angles = torch.tensor([0.0, 0.3, -0.7])
    env.scene["robot"].data.heading_w[:] = angles
    env.command_manager.get_command.return_value.zero_()
    velocity = torch.stack(
        (0.2 * angles.cos() - 0.1 * angles.sin(), 0.2 * angles.sin() + 0.1 * angles.cos(), torch.zeros(3)), dim=-1
    )
    case = (env, cfg.func(cfg, env), cfg.params)
    for _ in range(4):
        actual = _step_motion_direction(case, velocity)
        torch.testing.assert_close(actual, torch.full((3,), math.exp(-0.6)))


@pytest.mark.parametrize("reverse_order", (False, True))
def test_com_tracking_uses_independent_history_and_standard_weighting(motion_direction_case, reverse_order):
    env, _, _ = motion_direction_case
    env.sim = Mock()
    env.sim.is_playing.return_value = True
    env.max_episode_length_s = 20.0
    rewards = SchaefflerBipedalLegFlatEnvCfg().rewards
    terms = {
        "track_com_linear_velocity": rewards.track_com_linear_velocity,
        "track_com_yaw_rate": rewards.track_com_yaw_rate,
    }
    for term in terms.values():
        term.params["window_s"] = 0.03
    terms["track_com_linear_velocity"].weight = 2.0
    terms["track_com_yaw_rate"].weight = 0.5
    if reverse_order:
        terms = dict(reversed(terms.items()))
    manager = RewardManager(terms, env)
    for step in range(1, 7):
        env.scene["robot"].data.root_com_pos_w[:, 0] += 3.0 * env.step_dt
        env.common_step_counter += 1
        actual = manager.compute(env.step_dt)
        expected = (2.0 + (0.5 if step >= 6 else 0.0)) * env.step_dt
        torch.testing.assert_close(actual, torch.full((3,), expected))
    log = manager.reset([0, 1])
    assert log["Episode_Reward/track_com_linear_velocity"] == pytest.approx(2.0 * 6 * env.step_dt / 20.0)
    assert log["Episode_Reward/track_com_yaw_rate"] == pytest.approx(0.5 * env.step_dt / 20.0)


def test_com_tracking_partial_reset_and_skipped_calls_do_not_mix_histories(com_tracking_case):
    env, term, params = com_tracking_case
    for _ in range(term._history_steps):
        previous = _step_motion_direction(com_tracking_case, [3.0, 0.0, 0.0])
    other_history = term._position_history[:, 0].clone()
    env.scene["robot"].data.heading_w[1] = math.pi / 2
    term.reset([1])
    torch.testing.assert_close(term._position_history[:, 0], other_history)
    torch.testing.assert_close(previous, torch.ones(3))
    torch.testing.assert_close(term(env, **params), torch.tensor([1.0, 0.0, 1.0]))
    velocity = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 0.0, 0.0]]
    for _ in range(term._history_steps):
        actual = _step_motion_direction(com_tracking_case, velocity)
    torch.testing.assert_close(actual, torch.ones(3))
    env.common_step_counter += 100
    env.scene["robot"].data.root_com_pos_w += 100.0
    torch.testing.assert_close(term(env, **params), torch.zeros(3))
    assert (term._sample_count == 0).all()
    for _ in range(term._history_steps):
        actual = _step_motion_direction(com_tracking_case, velocity)
    torch.testing.assert_close(actual, torch.ones(3), atol=1.0e-5, rtol=0.0)


@pytest.mark.parametrize("speed", (0.0, 0.1))
@pytest.mark.parametrize("forward_command", (0.0, 3.0))
def test_com_yaw_rate_falls_back_to_measured_angular_velocity(motion_direction_case, speed, forward_command):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_yaw_rate
    cfg.params["window_s"] = 0.03
    case = (env, cfg.func(cfg, env), cfg.params)
    env.command_manager.get_command.return_value[:] = torch.tensor([forward_command, 0.0, 1.0])
    data = env.scene["robot"].data
    data.root_ang_vel_w[:, :2] = 999.0  # Only measured world-Z angular velocity enters the fallback.
    data.root_ang_vel_w[:, 2] = torch.tensor([-1.0, 0.0, 1.0])
    for _ in range(10):
        actual = _step_motion_direction(case, [speed, 0.0, 0.0])
        torch.testing.assert_close(actual, torch.exp(torch.tensor([-20.0, -5.0, 0.0])))
        torch.testing.assert_close(case[1](env, **cfg.params), actual)


def test_com_yaw_rate_uses_body_feedback_when_commanded_translation_stops(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_yaw_rate
    cfg.params["window_s"] = 0.03
    case = (env, cfg.func(cfg, env), cfg.params)
    for _ in range(6):
        _step_motion_direction(case, [3.0, 0.0, 0.0])
    env.command_manager.get_command.return_value[:] = torch.tensor([0.0, 0.0, 0.5])
    env.scene["robot"].data.root_ang_vel_w[:, 2] = torch.tensor([0.0, 0.5, 1.0])
    # The robot is still translating, but there is no commanded travel direction.
    for _ in range(8):
        actual = _step_motion_direction(case, [3.0, 0.0, 0.0])
        torch.testing.assert_close(actual, torch.exp(torch.tensor([-1.25, 0.0, -1.25])))


def test_com_yaw_rate_switches_between_body_and_com_feedback(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_yaw_rate
    cfg.params["window_s"] = 0.03
    case = (env, cfg.func(cfg, env), cfg.params)
    env.scene["robot"].data.root_ang_vel_w[:, 2] = 1.0
    for speed in (0.0, 3.0, 0.0, 3.0):
        for _ in range(8):
            actual = _step_motion_direction(case, [speed, 0.0, 0.0])
            assert torch.isfinite(actual).all()
        expected = 1.0 if speed else math.exp(-5.0)
        torch.testing.assert_close(actual, torch.full((3,), expected))


def test_low_motion_body_feedback_does_not_hide_linear_tracking_error(motion_direction_case):
    env, _, _ = motion_direction_case
    env.scene["robot"].data.root_ang_vel_w.zero_()
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards
    terms = (cfg.base_motion_direction, cfg.track_com_yaw_rate, cfg.track_com_linear_velocity)
    cfg.track_com_linear_velocity.params.update(sigma=2.0, final_sigma=2.0)
    instances = [term.func(term, env) for term in terms]
    for _ in range(4):
        env.common_step_counter += 1
        scores = [term(env, **term_cfg.params) for term, term_cfg in zip(instances, terms)]
        torch.testing.assert_close(scores[0], torch.ones(3))  # Correct measured body heading.
        torch.testing.assert_close(scores[1], torch.ones(3))  # Correct measured zero angular velocity.
        torch.testing.assert_close(scores[2], torch.full((3,), math.exp(-18.0)))  # Missing 3 m/s translation.


def test_com_linear_tracking_preserves_curriculum_and_feedback_from_rest(motion_direction_case):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_linear_velocity
    cfg.params.update(window_s=0.03, warmup_steps=2, ramp_steps=4)
    case = (env, cfg.func(cfg, env), cfg.params)
    snapshots = []
    for step in range(1, 8):
        actual = _step_motion_direction(case, [0.0, 0.0, 0.0])
        sigma = 0.1 + 1.9 * min(max((step - 2) / 4, 0.0), 1.0)
        torch.testing.assert_close(actual, torch.full((3,), math.exp(-9.0 * sigma)))
        snapshots.append(env.extras["log"])
    assert snapshots[0]["Curriculum/com_linear_tracking_sigma"] == 0.1
    assert snapshots[-1]["Curriculum/com_linear_tracking_sigma"] == 2.0


@pytest.mark.parametrize("parameter", ("window_s", "sigma", "min_speed"))
@pytest.mark.parametrize("value", (0.0, -0.1, float("nan"), float("inf")))
def test_com_yaw_rate_rejects_invalid_parameters(motion_direction_case, parameter, value):
    env, _, _ = motion_direction_case
    cfg = SchaefflerBipedalLegFlatEnvCfg().rewards.track_com_yaw_rate
    cfg.params[parameter] = value
    with pytest.raises(ValueError, match=parameter):
        cfg.func(cfg, env)


@pytest.mark.parametrize(
    "reward_name, params",
    (
        ("track_lin_vel_xy_yaw_frame_exp", {"sigma": 4.0, "command_name": "base_velocity", "stand_threshold": 0.0}),
        ("track_ang_vel_z_world_exp", {"sigma": 4.0, "command_name": "base_velocity", "stand_threshold": 0.0}),
        (
            "feet_air_time",
            {
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1]),
                "threshold": 0.3,
            },
        ),
        (
            "feet_slide",
            {
                "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1]),
                "asset_cfg": SceneEntityCfg("robot", body_ids=[1, 2]),
            },
        ),
        (
            "feet_air_time_positive_biped",
            {
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1]),
                "threshold": 0.5,
            },
        ),
    ),
)
def test_local_reward_kernels_match_isaaclab_when_standing_branch_disabled(reward_env, reward_name, params):
    env = reward_env
    reward = getattr(schaeffler_rewards, reward_name)
    assert reward.__module__ == schaeffler_rewards.__name__
    actual = reward(env, **params)
    baseline_params = dict(params)
    if "sigma" in baseline_params:
        baseline_params["std"] = baseline_params.pop("sigma") ** -0.5
        baseline_params.pop("stand_threshold")
    expected = getattr(velocity_rewards, reward_name)(env, **baseline_params)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert actual.shape == (3,) and torch.isfinite(actual).all()
    if reward_name == "feet_air_time":
        torch.testing.assert_close(actual, torch.tensor([0.4, 0.0, 0.0]))


@pytest.mark.parametrize("direction", (-1.0, 1.0))
def test_feet_slide_penalizes_pure_yaw_only_for_selected_contacting_feet(reward_env, direction):
    data = reward_env.scene["robot"].data
    data.body_lin_vel_w.zero_()
    # Large non-foot speeds and foot pitch/roll rates must not enter the yaw term.
    data.body_ang_vel_w.fill_(1000.0)
    data.body_ang_vel_w[:, 1, 2] = direction * 2.0
    data.body_ang_vel_w[:, 2, 2] = direction * -3.0
    forces = reward_env.scene.sensors["contact_forces"].data.net_forces_w_history
    forces[:, :, [0, 2], 2] = 1000.0  # Non-foot contacts, including in the airborne environment.
    params = {
        "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1]),
        "asset_cfg": SceneEntityCfg("robot", body_ids=[1, 2]),
        "spin_radius": 0.1,
    }
    actual = schaeffler_rewards.feet_slide(reward_env, **params)
    torch.testing.assert_close(actual, torch.tensor([0.2, 0.3, 0.0]))
    # Two feet counter-rotating must add penalties, not cancel their signed rates.
    forces[0, 0, 1, 2] = 5.0
    torch.testing.assert_close(schaeffler_rewards.feet_slide(reward_env, **params), torch.tensor([0.5, 0.3, 0.0]))


def test_feet_slide_adds_radius_scaled_spin_without_changing_translation(reward_env):
    params = {
        "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1]),
        "asset_cfg": SceneEntityCfg("robot", body_ids=[1, 2]),
    }
    baseline = velocity_rewards.feet_slide(reward_env, **params)
    data = reward_env.scene["robot"].data
    data.body_ang_vel_w[:, 1, 2] = 2.0
    data.body_ang_vel_w[:, 2, 2] = -3.0
    torch.testing.assert_close(
        schaeffler_rewards.feet_slide(reward_env, spin_radius=0.2, **params), baseline + torch.tensor([0.4, 0.6, 0.0])
    )
    torch.testing.assert_close(schaeffler_rewards.feet_slide(reward_env, spin_radius=0.0, **params), baseline)
    data.body_ang_vel_w[..., 2] = 0.0
    data.body_ang_vel_w[..., :2] = 100.0
    torch.testing.assert_close(schaeffler_rewards.feet_slide(reward_env, **params), baseline)


def test_complete_reference_reward_inventory_is_available():
    names = (
        "ActionSmoothness",
        "ActionSmoothnessWithCurriculum",
        "action_rate_with_curriculum",
        "energy_cost_with_curriculum",
        "feet_air_time_similarity",
        "track_lin_vel_xy_yaw_frame_exp",
        "track_ang_vel_z_world_exp",
        "feet_stumble",
        "feet_contact",
        "feet_contact_fixed",
        "feet_position",
        "feet_regulation",
        "feet_landing_velocity",
        "feet_z_velocity",
        "FootSoundSuppression",
        "base_height_tracking",
        "energy_cost",
        "feet_orientation",
        "base_orientation",
        "reward_waist_pos",
        "penalize_foot_stumble",
        "joint_deviation_exp",
    )
    assert all(callable(getattr(schaeffler_rewards, name)) for name in names)
    assert schaeffler_rewards.penalize_foot_stumble is schaeffler_rewards.feet_slide


@pytest.mark.parametrize("module", (schaeffler_rewards, schaeffler_events))
def test_local_reward_and_event_names_follow_python_conventions(module):
    for name, value in vars(module).items():
        if getattr(value, "__module__", None) != module.__name__:
            continue
        if inspect.isclass(value):
            assert re.fullmatch(r"_?[A-Z][A-Za-z0-9]*", name), name
        elif inspect.isfunction(value):
            assert re.fullmatch(r"_?[a-z][a-z0-9_]*", name), name


def test_reference_tracking_uses_absolute_error_only_for_standing(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    data.root_quat_w[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    data.root_lin_vel_w[:] = torch.tensor([0.1, 0.2, 0.0])
    data.root_ang_vel_w[:, 2] = 0.1
    env.command_manager.get_command.return_value[:] = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.2]])
    linear = schaeffler_rewards.track_lin_vel_xy_yaw_frame_exp(env, sigma=5.0, command_name="base_velocity")
    angular = schaeffler_rewards.track_ang_vel_z_world_exp(env, sigma=5.0, command_name="base_velocity")
    torch.testing.assert_close(linear, torch.exp(-5.0 * torch.tensor([0.3, 0.05, 0.05])))
    torch.testing.assert_close(angular, torch.exp(-5.0 * torch.tensor([0.1, 0.01, 0.01])))


def test_running_velocity_reward_preserves_a_signal_from_rest(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    data.root_quat_w[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    data.root_lin_vel_w.zero_()
    commands = env.command_manager.get_command.return_value
    commands.zero_()
    commands[:, 0] = torch.tensor([3.0, 4.5, 6.0])
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.track_linear_velocity
    reward = term.func(env, **term.params)
    torch.testing.assert_close(reward, torch.exp(-0.1 * commands[:, 0].square()))
    assert (reward > 0.02).all()
    data.root_lin_vel_w[:, 0] = 1.0
    assert (term.func(env, **term.params) > reward).all()


def test_velocity_reward_adjustment_is_shared_by_all_control_and_algorithm_profiles():
    tasks = [
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ]
    assert len(tasks) == 72
    for task in tasks:
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        assert cfg.rewards.track_linear_velocity.weight == 2.0
        assert cfg.rewards.track_linear_velocity.params["sigma"] == (2.0 if "-Play-" in task else 0.1)
        assert cfg.rewards.track_linear_velocity.params["final_sigma"] == 2.0
        assert cfg.rewards.track_linear_velocity.params["warmup_steps"] == 24000
        assert cfg.rewards.track_linear_velocity.params["ramp_steps"] == 96000
        assert cfg.rewards.track_angular_velocity.weight == 0.5
        assert cfg.rewards.track_angular_velocity.params["sigma"] == 5.0
        assert cfg.rewards.joint_velocity.weight == -1.0e-5
        assert cfg.scene.robot.actuators["hip_roll_yaw"].velocity_limit_sim == 20.0


@pytest.mark.parametrize("step, sigma", ((0, 0.1), (24000, 0.1), (72000, 1.05), (120000, 2.0), (240000, 2.0)))
def test_velocity_tracking_curriculum_schedule_and_maximum(reward_env, step, sigma):
    env = reward_env
    env.common_step_counter = step
    data = env.scene["robot"].data
    data.root_quat_w[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    commands = env.command_manager.get_command.return_value
    commands[:] = torch.tensor([3.0, 0.0, 0.0])
    data.root_lin_vel_w[:] = commands
    data.root_lin_vel_w[:, 0] -= torch.tensor([0.0, 0.5, 1.0])
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.track_linear_velocity
    reward = term.func(env, **term.params)
    torch.testing.assert_close(reward, torch.exp(-sigma * torch.tensor([0.0, 0.25, 1.0])))
    assert reward[0] * term.weight == 2.0
    assert env.extras["log"]["Curriculum/linear_tracking_sigma"] == pytest.approx(sigma)


def test_velocity_tracking_schedule_reset_resume_offset_and_log_snapshots(reward_env):
    env = reward_env
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.track_linear_velocity
    env.common_step_counter = 72000
    before = term.func(env, **term.params)
    first_log = env.extras["log"]
    env.episode_length_buf = torch.zeros(3, dtype=torch.long)
    torch.testing.assert_close(term.func(env, **term.params), before)
    # A new simulator can resume the same coefficient via the task parameter.
    env.common_step_counter = 0
    term.params["step_offset"] = 72000
    torch.testing.assert_close(term.func(env, **term.params), before)
    env.common_step_counter = 48000
    term.func(env, **term.params)
    assert first_log["Curriculum/linear_tracking_sigma"] == pytest.approx(1.05)
    assert env.extras["log"]["Curriculum/linear_tracking_sigma"] == 2.0
    assert first_log is not env.extras["log"]


@pytest.mark.parametrize(
    "changes",
    (
        {"sigma": 0.0},
        {"final_sigma": 0.01},
        {"final_sigma": float("nan")},
        {"warmup_steps": -1},
        {"ramp_steps": 0},
        {"step_offset": -1},
    ),
)
def test_velocity_tracking_schedule_rejects_invalid_parameters(reward_env, changes):
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.track_linear_velocity
    with pytest.raises(ValueError, match="Tracking curriculum"):
        term.func(reward_env, **{**term.params, **changes})


def test_contact_rewards_distinguish_current_support_history_and_legacy_behavior(reward_env):
    env = reward_env
    sensor = env.scene.sensors["contact_forces"]
    selection = SceneEntityCfg("contact_forces", body_ids=[3, 1])
    env.command_manager.get_command.return_value[:] = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sensor.data.net_forces_w.zero_()
    sensor.data.net_forces_w[0, [3, 1], 2] = 10.0
    sensor.data.net_forces_w_history.zero_()
    sensor.data.net_forces_w_history[1, -1, [3, 1], 2] = 10.0  # Old support must not count as current standing contact.
    sensor.data.net_forces_w_history[2, -1, 3, 2] = 10.0
    torch.testing.assert_close(
        schaeffler_rewards.feet_contact_fixed(env, selection, "base_velocity"), torch.tensor([1.0, 0.0, 1.0])
    )
    torch.testing.assert_close(schaeffler_rewards.feet_contact(env, selection, "base_velocity"), torch.ones(3))
    sensor.data.net_forces_w_history = None
    torch.testing.assert_close(
        schaeffler_rewards.feet_contact_fixed(env, selection, "base_velocity"), torch.tensor([1.0, 0.0, 0.0])
    )
    sensor.data.net_forces_w.zero_()
    sensor.data.net_forces_w[0, 3] = torch.tensor([3.0, 0.0, 0.5])
    sensor.data.net_forces_w[1, 1] = torch.tensor([3.0, 0.0, 5.0])
    sensor.data.net_forces_w[:, 0, 0] = 999.0  # Unselected body is not a foot.
    torch.testing.assert_close(schaeffler_rewards.feet_stumble(env, selection), torch.tensor([1, 0, 0]))


def test_dense_air_time_and_similarity_handle_contact_gates(reward_env):
    env = reward_env
    sensor = env.scene.sensors["contact_forces"]
    selection = SceneEntityCfg("contact_forces", body_ids=[3, 1])
    sensor.data.current_contact_time[:, 3] = 0.2
    sensor.data.current_air_time[:, 1] = 0.3
    sensor.data.current_contact_time[2, 1] = 0.2
    torch.testing.assert_close(
        schaeffler_rewards.feet_air_time_positive_biped(env, "base_velocity", 0.5, selection),
        torch.tensor([0.2, 0.0, 0.0]),
    )
    expected = torch.exp(torch.tensor([-0.8, -0.8, 0.0])) * torch.tensor([1.0, 1.0, 0.0])
    torch.testing.assert_close(schaeffler_rewards.feet_air_time_similarity(env, selection), expected)
    sensor.data.last_air_time[1, 1] = 0.0
    expected[1] = 0.0
    torch.testing.assert_close(schaeffler_rewards.feet_air_time_similarity(env, selection), expected)
    with pytest.raises(ValueError, match="exactly two"):
        schaeffler_rewards.feet_air_time_similarity(env, SceneEntityCfg("contact_forces", body_ids=[3]))


@pytest.mark.parametrize("air_time, expected", ((0.1, -0.1), (0.2, 0.0), (0.3, 0.1), (0.4, 0.2), (2.0, 0.2)))
def test_running_touchdown_reward_caps_long_flight_and_keeps_contact_command_gates(reward_env, air_time, expected):
    env = reward_env
    sensor = env.scene.sensors["contact_forces"]
    sensor.data.last_air_time.fill_(air_time)
    original = sensor.data.last_air_time.clone()
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.feet_air_time
    params = {**term.params, "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1])}
    torch.testing.assert_close(term.func(env, **params), torch.tensor([expected, 0.0, 0.0]))
    torch.testing.assert_close(sensor.data.last_air_time, original)


def test_running_dense_air_time_caps_single_support(reward_env):
    sensor = reward_env.scene.sensors["contact_forces"]
    sensor.data.current_contact_time[:, 3] = 2.0
    sensor.data.current_air_time[:, 1] = 2.0
    sensor.data.current_contact_time[2, 1] = 2.0  # Double support earns no single-support bonus.
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.feet_air_time_dense
    params = {**term.params, "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[3, 1])}
    torch.testing.assert_close(term.func(reward_env, **params), torch.tensor([0.25, 0.0, 0.0]))


def test_touchdown_air_time_cap_cannot_be_below_threshold(reward_env):
    with pytest.raises(ValueError, match="max_air_time"):
        schaeffler_rewards.feet_air_time(
            reward_env, "base_velocity", SceneEntityCfg("contact_forces", body_ids=[3, 1]), 0.2, max_air_time=0.1
        )


@pytest.mark.parametrize("lower,upper", ((-0.8, 0.4), (-0.5, 0.5)))
def test_joint_pos_range_penalizes_only_actual_selected_angles_outside_band(reward_env, lower, upper):
    data = reward_env.scene["robot"].data
    selection = SceneEntityCfg("robot", joint_ids=[2, 1])
    data.joint_pos[:, selection.joint_ids] = torch.tensor(
        [[lower, upper], [(lower + upper) / 2, upper + 0.2], [lower - 0.3, upper + 0.4]]
    )
    original = data.joint_pos.clone()
    expected = torch.tensor([0.0, 0.04, 0.25])
    params = {"asset_cfg": selection, "lower": lower, "upper": upper}
    torch.testing.assert_close(schaeffler_rewards.joint_pos_range_l2(reward_env, **params), expected)
    # Flight and stance use the same joint-angle band, regardless of action targets.
    reward_env.scene.sensors["contact_forces"].data.net_forces_w.zero_()
    reward_env.action_manager.action.fill_(99.0)
    torch.testing.assert_close(schaeffler_rewards.joint_pos_range_l2(reward_env, **params), expected)
    reward_env.scene.sensors["contact_forces"].data.net_forces_w.fill_(100.0)
    params["asset_cfg"] = SceneEntityCfg("robot", joint_ids=[1, 2])
    torch.testing.assert_close(schaeffler_rewards.joint_pos_range_l2(reward_env, **params), expected)
    torch.testing.assert_close(data.joint_pos, original)


def test_joint_pos_range_has_restoring_gradients_without_touching_display_joints(reward_env):
    data = reward_env.scene["robot"].data
    data.joint_pos[:, [2, 1]] = torch.tensor([[-0.25, 0.0], [-1.0, 0.7], [-0.8, 0.4]])
    data.joint_pos.requires_grad_()
    penalty = schaeffler_rewards.joint_pos_range_l2(
        reward_env, SceneEntityCfg("robot", joint_ids=[2, 1]), lower=-0.8, upper=0.4
    )
    penalty.sum().backward()
    expected = torch.zeros_like(data.joint_pos)
    expected[1, [2, 1]] = torch.tensor([-0.4, 0.6])
    torch.testing.assert_close(data.joint_pos.grad, expected)


@pytest.mark.parametrize("lower,upper", ((0.0, 0.0), (0.5, -0.5), (-math.inf, 0.5), (-0.5, math.nan)))
def test_joint_pos_range_rejects_invalid_band(reward_env, lower, upper):
    with pytest.raises(ValueError, match="finite.*lower.*upper"):
        schaeffler_rewards.joint_pos_range_l2(
            reward_env, SceneEntityCfg("robot", joint_ids=[2, 1]), lower=lower, upper=upper
        )


def test_output_energy_posture_and_curricula_ignore_display_joints(reward_env):
    env = reward_env
    selection = SceneEntityCfg("robot", joint_ids=[2, 1])
    torch.testing.assert_close(schaeffler_rewards.energy_cost(env, selection), torch.full((3,), 23.0))
    expected_posture = torch.exp(-3.0 * (torch.tensor(0.13).sqrt() - 0.1)).expand(3)
    torch.testing.assert_close(schaeffler_rewards.joint_deviation_exp(env, selection), expected_posture)
    torch.testing.assert_close(
        schaeffler_rewards.reward_waist_pos(env, selection), torch.exp(torch.tensor(-2.5)).expand(3)
    )
    env.scene["robot"].find_joints = Mock(return_value=([2, 1], ["yaw", "roll"]))
    torch.testing.assert_close(
        schaeffler_rewards.reward_waist_pos(env, selection, joint_names=["yaw", "roll"]),
        torch.exp(torch.tensor(-2.5)).expand(3),
    )
    env.action_manager.action[:] = torch.tensor([1.0, 2.0])
    for step, scale in ((0, 0.1), (4799, 0.1), (4800, 0.1**0.8), (9600, 0.1 ** (0.8**2))):
        env.common_step_counter = step
        params = {"start_scale": 0.1, "power": 0.8, "interval_steps": 4800}
        torch.testing.assert_close(
            schaeffler_rewards.energy_cost_with_curriculum(env, selection, **params), torch.full((3,), 23.0 * scale)
        )
        torch.testing.assert_close(
            schaeffler_rewards.action_rate_with_curriculum(env, **params), torch.full((3,), 5.0 * scale)
        )


def test_stance_targets_follow_explicit_foot_order_and_base_heading(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    selection = SceneEntityCfg("robot", body_ids=[2, 1])
    targets = ((0.0556, -0.12, -1.0293), (0.0556, 0.12, -1.0293))
    env.command_manager.get_command.return_value.zero_()
    zeros = torch.zeros(3)
    data.root_quat_w = quat_from_euler_xyz(zeros, zeros, torch.full((3,), torch.pi / 2))
    rotated = torch.tensor([[0.12, 0.0556, -1.0293], [-0.12, 0.0556, -1.0293]])
    data.body_pos_w[:, selection.body_ids] = data.root_pos_w[:, None] + rotated
    torch.testing.assert_close(
        schaeffler_rewards.feet_position(env, selection, "base_velocity", targets), torch.ones(3)
    )
    data.body_pos_w[:, 2, 0] += 0.1
    env.command_manager.get_command.return_value[0, 0] = 1.0
    torch.testing.assert_close(
        schaeffler_rewards.feet_position(env, selection, "base_velocity", targets),
        torch.exp(torch.tensor([0.0, -0.3, -0.3])),
    )
    with pytest.raises(ValueError, match="selected foot count"):
        schaeffler_rewards.feet_position(env, selection, "base_velocity", targets[:1])


def test_humanoid_distance_rewards_are_disabled_in_all_schaeffler_profiles():
    tasks = [
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ]
    assert len(tasks) == 72
    for task in tasks:
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        for name, bodies, maximum in (
            ("feet_distance", ["right_ankle_3_link", "left_ankle_3_link"], 0.5),
            ("knee_distance", ["right_knee_cd_link", "left_knee_cd_link"], 0.25),
        ):
            term = getattr(cfg.rewards, name)
            assert term.weight == 0.0, task
            assert term.func is getattr(schaeffler_rewards, name)
            assert term.params["min_dist"] == 0.2
            assert term.params["max_dist"] == maximum
            selection = term.params["asset_cfg"]
            assert selection.name == "robot"
            assert selection.body_names == bodies
            assert selection.preserve_order


@pytest.mark.parametrize("reward_name, maximum", (("feet_distance", 0.5), ("knee_distance", 0.25)))
def test_humanoid_distance_rewards_match_reference_band(reward_env, reward_name, maximum):
    reward = getattr(schaeffler_rewards, reward_name)
    data = reward_env.scene["robot"].data
    minimum = 0.2
    distances = torch.tensor([0.0, 0.19, minimum, (minimum + maximum) / 2, maximum, maximum + 0.01, maximum + 1.0])
    reward_env.num_envs = len(distances)
    # Only the two selected bodies count, not other physical or display links.
    data.body_pos_w = torch.full((len(distances), 4, 3), 999.0)
    data.body_pos_w[:, [3, 1]] = 0.0
    data.body_pos_w[:, 1, 1] = distances
    selection = SceneEntityCfg("robot", body_ids=[3, 1])
    actual = reward(reward_env, selection, min_dist=minimum, max_dist=maximum)
    lower = torch.clamp(distances - minimum, -0.5, 0.0)
    upper = torch.clamp(distances - maximum, 0.0, 0.5)
    expected = (torch.exp(-100.0 * lower.abs()) + torch.exp(-100.0 * upper.abs())) / 2
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[2:5], torch.ones(3))
    assert actual.shape == distances.shape and torch.isfinite(actual).all()
    assert 0.5 <= actual[0] < actual[1] < 1.0
    assert 0.5 <= actual[-1] < actual[-2] < 1.0
    reward_env.command_manager.get_command.assert_not_called()


@pytest.mark.parametrize("reward_name", ("feet_distance", "knee_distance"))
def test_humanoid_distance_rewards_use_xy_and_ignore_pair_order(reward_env, reward_name):
    reward = getattr(schaeffler_rewards, reward_name)
    data = reward_env.scene["robot"].data
    data.body_pos_w[:, 1] = torch.tensor([0.0, 0.0, 2.0])
    data.body_pos_w[:, 3] = torch.tensor([0.09, 0.12, -3.0])  # XY distance 0.15, independent of Z.
    params = {"min_dist": 0.2, "max_dist": 0.5}
    selection = SceneEntityCfg("robot", body_ids=[3, 1])
    expected = torch.full((3,), (1.0 + np.exp(-5.0)) / 2)
    torch.testing.assert_close(reward(reward_env, selection, **params), expected)
    # A 90-degree world-yaw rotation and translation must leave the distance unchanged.
    xy = data.body_pos_w[..., :2].clone()
    data.body_pos_w[..., 0] = -xy[..., 1] + 10.0
    data.body_pos_w[..., 1] = xy[..., 0] - 5.0
    data.body_pos_w[:, 3, 2] += 100.0
    torch.testing.assert_close(reward(reward_env, selection, **params), expected)
    torch.testing.assert_close(reward(reward_env, SceneEntityCfg("robot", body_ids=[1, 3]), **params), expected)


@pytest.mark.parametrize("reward_name", ("feet_distance", "knee_distance"))
@pytest.mark.parametrize("body_ids", ([1], [1, 2, 3]))
def test_humanoid_distance_rewards_require_two_bodies(reward_env, reward_name, body_ids):
    with pytest.raises(ValueError, match="exactly two"):
        getattr(schaeffler_rewards, reward_name)(reward_env, SceneEntityCfg("robot", body_ids=body_ids), 0.2, 0.5)


@pytest.mark.parametrize("reward_name", ("feet_distance", "knee_distance"))
@pytest.mark.parametrize("minimum, maximum", ((-0.1, 0.5), (0.3, 0.2)))
def test_humanoid_distance_rewards_reject_invalid_bands(reward_env, reward_name, minimum, maximum):
    with pytest.raises(ValueError, match="0 <= min_dist <= max_dist"):
        getattr(schaeffler_rewards, reward_name)(reward_env, SceneEntityCfg("robot", body_ids=[1, 3]), minimum, maximum)


def test_height_and_clearance_support_flat_origins_and_missing_ray_hits(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    selection = SceneEntityCfg("robot", body_ids=[1, 2])
    expected_height = torch.exp(-30.0 * torch.tensor([0.0, 0.0, 0.11]))
    torch.testing.assert_close(schaeffler_rewards.base_height_tracking(env, 1.11), expected_height)
    data.body_pos_w[:, selection.body_ids, 2] = env.scene.env_origins[:, 2:3] + 0.0807
    data.body_lin_vel_w.zero_()
    data.body_lin_vel_w[:, 1, 0] = 2.0
    data.body_lin_vel_w[:, 2, 0] = 1.0
    torch.testing.assert_close(schaeffler_rewards.feet_regulation(env, selection, 0.0807, 1.11), torch.full((3,), 5.0))
    data.body_pos_w[:, selection.body_ids, 2] += 0.111
    torch.testing.assert_close(
        schaeffler_rewards.feet_regulation(env, selection, 0.0807, 1.11), torch.exp(torch.tensor(-4.0)).expand(3) * 5.0
    )
    hits = torch.zeros(3, 2, 3)
    hits[..., 2] = torch.tensor([[float("inf"), float("nan")], [2.0, 3.0], [0.0, float("-inf")]])
    scanner = SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits))
    env.scene.sensors["height_scanner"] = scanner
    scan_cfg = SceneEntityCfg("height_scanner")
    expected_height[1] = torch.exp(torch.tensor(-30.0))
    torch.testing.assert_close(schaeffler_rewards.base_height_tracking(env, 1.11, sensor_cfg=scan_cfg), expected_height)
    scanner.data.ray_hits_w = None
    expected_height[1] = 1.0
    torch.testing.assert_close(schaeffler_rewards.base_height_tracking(env, 1.11, sensor_cfg=scan_cfg), expected_height)


@pytest.mark.parametrize("height, expected", ((1.0, 0.05), (1.05, 0.0), (1.15, 0.0), (1.25, 0.0), (1.3, 0.05)))
def test_running_height_band_allows_bounce_above_local_ground(reward_env, height, expected):
    reward_env.scene["robot"].data.root_pos_w[:, 2] = reward_env.scene.env_origins[:, 2] + height
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.base_height
    torch.testing.assert_close(term.func(reward_env, **term.params), torch.exp(torch.full((3,), -30.0 * expected)))


def test_height_tolerance_cannot_be_negative(reward_env):
    with pytest.raises(ValueError, match="tolerance"):
        schaeffler_rewards.base_height_tracking(reward_env, 1.0, tolerance=-0.1)


def test_orientation_rewards_wrap_angles_and_ignore_foot_yaw_when_turning(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    zeros = torch.zeros(3)
    roll = torch.tensor([0.1, -0.1, 0.0])
    data.root_quat_w = quat_from_euler_xyz(roll, zeros, zeros)
    torch.testing.assert_close(schaeffler_rewards.base_orientation(env), torch.exp(torch.tensor([-1.0, -1.0, 0.0])))
    selection = SceneEntityCfg("robot", body_ids=[1, 2])
    data.body_quat_w[:, selection.body_ids] = data.root_quat_w[:, None]
    torch.testing.assert_close(
        schaeffler_rewards.feet_orientation(env, selection, "base_velocity"), torch.exp(torch.tensor([-0.4, -0.4, 0.0]))
    )
    data.root_quat_w = quat_from_euler_xyz(zeros, zeros, torch.full((3,), torch.pi - 0.05))
    data.body_quat_w[:, selection.body_ids] = quat_from_euler_xyz(zeros, zeros, torch.full((3,), -torch.pi + 0.05))[
        :, None
    ]
    env.command_manager.get_command.return_value[2, 2] = 0.2
    torch.testing.assert_close(
        schaeffler_rewards.feet_orientation(env, selection, "base_velocity"), torch.exp(torch.tensor([-0.4, -0.4, 0.0]))
    )


def test_running_base_lean_band_and_calibrated_motion_height(reward_env):
    env = reward_env
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.base_orientation
    roll = torch.tensor([0.15, -0.2, 0.0])
    pitch = torch.tensor([-0.4, 0.3, 0.5])
    env.scene["robot"].data.root_quat_w = quat_from_euler_xyz(roll, pitch, torch.zeros(3))
    torch.testing.assert_close(term.func(env, **term.params), torch.exp(torch.tensor([0.0, -0.5, -1.0])))
    motion = SchaefflerMotion(DEFAULT_MOTION_FILE, SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES)
    env.scene["robot"].data.root_quat_w = torch.from_numpy(motion.root_state[:, 3:7])
    torch.testing.assert_close(term.func(env, **term.params), torch.ones(motion.num_frames))
    height = SchaefflerBipedalLegFlatEnvCfg().rewards.base_height.params
    assert (np.abs(motion.root_state[:, 2] - height["target_height"]) <= height["tolerance"]).all()


def test_foot_orientation_cost_gates_current_contact_and_allows_swing_and_toe_off(reward_env):
    env = reward_env
    data = env.scene["robot"].data
    data.root_quat_w[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    env.command_manager.get_command.return_value[:] = torch.tensor([3.0, 0.0, 0.0])
    asset_cfg = SceneEntityCfg("robot", body_ids=[1, 2])
    sensor_cfg = SceneEntityCfg("contact_forces", body_ids=[3, 1])
    sensor = env.scene.sensors["contact_forces"]
    sensor.data.net_forces_w.zero_()
    sensor.data.net_forces_w[:2, 3, 2] = 20.0
    # Old contact and unselected bodies cannot constrain the flying third row.
    sensor.data.net_forces_w_history[:, :, :, 2] = 100.0
    sensor.data.net_forces_w[2, 0, 2] = 100.0
    zeros = torch.zeros(3)
    data.body_quat_w[:, 1] = quat_from_euler_xyz(zeros, torch.tensor([0.3, 0.5, 1.0]), zeros)
    data.body_quat_w[:, 2] = quat_from_euler_xyz(zeros, torch.ones(3), zeros)  # Unconstrained swing foot.
    term = SchaefflerBipedalLegFlatEnvCfg().rewards.feet_orientation
    params = {**term.params, "asset_cfg": asset_cfg, "sensor_cfg": sensor_cfg}
    cost = term.func(env, **params)
    torch.testing.assert_close(cost, torch.tensor([0.0, 1.0 - math.exp(-0.3), 0.0]))
    assert ((cost >= 0.0) & (cost <= 1.0)).all()
    assert (cost * term.weight <= 0.0).all()
    # Aligned contact costs the same zero as flight: no contact-count bonus.
    data.body_quat_w[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    torch.testing.assert_close(term.func(env, **params), torch.zeros(3))
    with pytest.raises(ValueError, match="matching sensor"):
        term.func(env, **{**params, "sensor_cfg": SceneEntityCfg("contact_forces", body_ids=[1])})


@pytest.mark.parametrize("term_name", ("base_orientation", "feet_orientation"))
@pytest.mark.parametrize("parameter", ("roll_tolerance", "pitch_tolerance"))
def test_orientation_tolerances_cannot_be_negative(reward_env, term_name, parameter):
    term = getattr(SchaefflerBipedalLegFlatEnvCfg().rewards, term_name)
    with pytest.raises(ValueError, match="nonnegative"):
        term.func(reward_env, **{**term.params, parameter: -0.1})


def test_all_profiles_allow_running_flight_without_single_support_bonuses():
    tasks = [
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ]
    for task in tasks:
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        assert cfg.rewards.feet_contact.weight == cfg.rewards.feet_air_time_dense.weight == 0.0
        assert cfg.rewards.feet_orientation.func is schaeffler_rewards.feet_orientation_in_contact
        assert cfg.rewards.feet_orientation.weight < 0.0
        assert cfg.rewards.feet_air_time.weight == 10.0


def test_landing_rewards_use_asset_indices_not_sensor_indices(reward_env):
    env = reward_env
    asset_cfg = SceneEntityCfg("robot", body_ids=[1, 2])
    sensor_cfg = SceneEntityCfg("contact_forces", body_ids=[3, 1])
    velocity = env.scene["robot"].data.body_lin_vel_w
    velocity[:, 0, 2] = -999.0
    velocity[:, 1, 2] = -1.0
    velocity[:, 2, 2] = -2.0
    torch.testing.assert_close(
        schaeffler_rewards.feet_landing_velocity(env, asset_cfg, sensor_cfg), torch.tensor([0.5625, 3.625, 0.0])
    )
    torch.testing.assert_close(schaeffler_rewards.feet_z_velocity(env, asset_cfg), torch.full((3,), 5.0))


@pytest.mark.parametrize("with_curriculum", (False, True))
def test_action_smoothness_is_resettable_idempotent_and_uses_raw_actions(reward_env, with_curriculum):
    env = reward_env
    term_class = (
        schaeffler_rewards.ActionSmoothnessWithCurriculum if with_curriculum else schaeffler_rewards.ActionSmoothness
    )
    params = {"start_scale": 0.1, "power": 0.8, "interval_steps": 4800} if with_curriculum else {}
    term = term_class(RewardTermCfg(func=term_class, weight=-1.0, params=params), env)
    scale = 0.1 if with_curriculum else 1.0
    torch.testing.assert_close(term(env, **params), torch.zeros(3))
    env.common_step_counter = 1
    env.action_manager.action[:] = torch.tensor([1.0, 2.0])
    torch.testing.assert_close(term(env, **params), torch.full((3,), 5.0 * scale))
    result = term(env, **params)
    result.add_(100.0)
    torch.testing.assert_close(term(env, **params), torch.full((3,), 5.0 * scale))
    env.common_step_counter = 2
    env.action_manager.prev_action.copy_(env.action_manager.action)
    env.action_manager.action *= 2.0
    torch.testing.assert_close(term(env, **params), torch.zeros(3))
    term.reset(torch.tensor([0]))
    env.action_manager.prev_action.copy_(env.action_manager.action)
    env.action_manager.action[:] = torch.tensor([3.0, 6.0])
    env.action_manager.prev_action[0] = 0.0
    env.action_manager.action[0] = torch.tensor([1.0, 2.0])
    env.common_step_counter = 3
    torch.testing.assert_close(term(env, **params), torch.tensor([5.0 * scale, 0.0, 0.0]))
    assert not hasattr(env.action_manager, "_prev_prev_action")
    term.reset()
    torch.testing.assert_close(term(env, **params), torch.zeros(3))


def test_foot_sound_history_does_not_leak_across_resets_or_repeated_calls(reward_env):
    env = reward_env
    selection = SceneEntityCfg("robot", body_ids=[1, 2])
    cfg = RewardTermCfg(func=schaeffler_rewards.FootSoundSuppression, weight=-1.0, params={"asset_cfg": selection})
    term = schaeffler_rewards.FootSoundSuppression(cfg, env)
    velocity = env.scene["robot"].data.body_lin_vel_w
    torch.testing.assert_close(term(env, selection), torch.zeros(3))
    env.common_step_counter = 1
    velocity[:, selection.body_ids, 2] -= 0.2
    velocity[:, 3, 2] = -999.0
    torch.testing.assert_close(term(env, selection), torch.full((3,), 0.08))
    torch.testing.assert_close(term(env, selection), torch.full((3,), 0.08))
    term.reset(torch.tensor([0]))
    torch.testing.assert_close(term(env, selection), torch.tensor([0.0, 0.08, 0.08]))
    env.common_step_counter = 2
    velocity[:, selection.body_ids, 2] += 0.3
    velocity[0, selection.body_ids, 2] += 100.0
    torch.testing.assert_close(term(env, selection), torch.tensor([0.0, 0.18, 0.18]))
    term.reset()
    env.common_step_counter = 3
    torch.testing.assert_close(term(env, selection), torch.zeros(3))


@pytest.mark.parametrize("env_ids", (None, torch.tensor([2, 0]), torch.tensor([], dtype=torch.long)))
def test_local_display_reset_invalidates_cache_and_writes_only_selected_environments(env_ids):
    position = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    velocity = -position.clone()
    display = SimpleNamespace(
        display_joint_names=["rod_b", "rod_a"],
        get_display_joint_state=Mock(return_value=(["rod_b", "rod_a"], position, velocity)),
    )
    no_display = SimpleNamespace(display_joint_names=[], get_display_joint_state=Mock())
    asset = SimpleNamespace(
        actuators={"display": display, "no_display": no_display},
        find_joints=Mock(return_value=([3, 1], ["rod_b", "rod_a"])),
        write_joint_state_to_sim=Mock(),
    )
    cache = {("robot", "display"): "stale", ("robot", "no_display"): "stale", ("other", "display"): "keep"}
    env = SimpleNamespace(scene={"robot": asset}, _parallel_transmission_observation_cache=cache)
    selected = slice(None) if env_ids is None else env_ids

    def sync(env_arg, ids_arg, asset_name, actuator_name):
        assert env_arg is env and asset_name == "robot"
        assert (asset_name, actuator_name) not in cache
        cache[asset_name, actuator_name] = "fresh"

    with patch.object(schaeffler_events, "sync_parallel_transmission_display_joints", side_effect=sync) as synchronize:
        for _ in range(2):  # Reset twice without advancing the simulation tick.
            schaeffler_events.reset_bipedal_leg_displays(env, env_ids, actuator_names=("display", "no_display"))
            call = asset.write_joint_state_to_sim.call_args
            torch.testing.assert_close(call.args[0], position[selected])
            torch.testing.assert_close(call.args[1], velocity[selected])
            assert call.kwargs["joint_ids"] == [3, 1]
            if env_ids is None:
                assert call.kwargs["env_ids"] is None
            else:
                torch.testing.assert_close(call.kwargs["env_ids"], env_ids)
            position += 10.0
        assert synchronize.call_count == 4
    assert asset.write_joint_state_to_sim.call_count == 2
    asset.find_joints.assert_called_with(["rod_b", "rod_a"], preserve_order=True)
    no_display.get_display_joint_state.assert_not_called()
    assert cache["other", "display"] == "keep"


@pytest.fixture
def reference_reset_env(monkeypatch):
    roots = torch.zeros(3, 13)
    roots[:, :3] = torch.tensor([[10.0, 20.0, 1.13], [30.0, 40.0, 2.13], [50.0, 60.0, 3.13]])
    roots[:, 3:7] = quat_from_euler_xyz(torch.zeros(3), torch.zeros(3), torch.tensor([0.0, 0.3, 1.57]))
    states = np.zeros((2, 13), dtype=np.float32)
    states[:, :3] = [[100.0, 200.0, 1.0], [101.0, 200.0, 1.05]]
    states[:, 3:7] = quat_from_euler_xyz(torch.tensor([0.1, 0.2]), torch.zeros(2), torch.zeros(2)).numpy()
    states[:, 7:10] = [[4.2, 0.0, 0.2], [6.5, 0.0, -0.2]]
    states[:, 10:13] = [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]
    motion = SimpleNamespace(
        root_state=states,
        joint_pos=np.array([[0.2, -0.3], [0.4, -0.5]], dtype=np.float32),
        joint_vel=np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float32),
    )
    loader = Mock(return_value=motion)
    monkeypatch.setattr(schaeffler_events, "SchaefflerMotion", loader)
    data = SimpleNamespace(
        root_pos_w=roots[:, :3],
        root_quat_w=roots[:, 3:7],
        root_link_lin_vel_w=roots[:, 7:10],
        joint_pos=torch.zeros(3, 4),
        joint_vel=torch.zeros(3, 4),
        soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0]]]).expand(3, 4, 2).clone(),
        joint_vel_limits=torch.full((3, 4), 20.0),
        soft_joint_vel_limits=torch.full((3, 4), 20.0),
    )
    data.joint_pos[:, [0, 2]] = 9.0  # Display columns must not receive output states.
    asset = SimpleNamespace(
        data=data,
        actuators={},
        write_root_link_state_to_sim=Mock(),
        write_joint_state_to_sim=Mock(),
        set_joint_position_target=Mock(),
        set_joint_velocity_target=Mock(),
    )

    def write_root(state, env_ids):
        roots[env_ids] = state

    def write_joints(positions, velocities, joint_ids, env_ids):
        data.joint_pos[env_ids[:, None], joint_ids] = positions
        data.joint_vel[env_ids[:, None], joint_ids] = velocities

    asset.write_root_link_state_to_sim.side_effect = write_root
    asset.write_joint_state_to_sim.side_effect = write_joints
    scene = MagicMock()
    scene.__getitem__.return_value = asset
    scene.env_origins = torch.tensor([[10.0, 20.0, 0.0], [30.0, 40.0, 1.0], [50.0, 60.0, 2.0]])
    command = SimpleNamespace(
        vel_command_b=torch.tensor([[5.0, 0.0, 0.0]]).repeat(3, 1),
        is_standing_env=torch.zeros(3, dtype=torch.bool),
        cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(3.0, 6.0))),
    )
    env = SimpleNamespace(
        scene=scene,
        num_envs=3,
        device="cpu",
        extras={},
        sim=Mock(),
        command_manager=SimpleNamespace(get_term=Mock(return_value=command)),
    )
    cfg = EventTermCfg(
        func=schaeffler_events.ResetFromMotion,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["a", "b"], joint_ids=[3, 1]),
            "motion_file": "motion.json",
            "reference_probability": 1.0,
            "command_name": "base_velocity",
        },
    )
    return env, asset, roots, command, cfg, loader


@pytest.mark.parametrize("cached_speed_limit", (0.0, 20.0))
def test_reference_reset_checks_initialized_simulator_speed_limits(reference_reset_env, cached_speed_limit):
    env, asset, _, _, cfg, _ = reference_reset_env
    # The actuator cache is zero until the first write_data_to_sim, while the
    # simulator limits are already available and can differ per environment.
    asset.data.soft_joint_vel_limits.fill_(cached_speed_limit)
    asset.data.joint_vel_limits[1, 1] = 0.0
    term = schaeffler_events.ResetFromMotion(cfg, env)
    term(env, None, **cfg.params)
    torch.testing.assert_close(term._frame_ids >= 0, torch.tensor([True, False, True]))
    term.reset()
    assert env.extras["log"]["Reset/reference_fraction"] == pytest.approx(2.0 / 3.0)
    assert (asset.data.soft_joint_vel_limits == cached_speed_limit).all()
    env.sim.step.assert_not_called()


@pytest.mark.parametrize("linear", (False, True))
def test_reference_reset_preserves_partial_selection_heading_velocities_and_native_targets(reference_reset_env, linear):
    env, asset, roots, command, cfg, loader = reference_reset_env
    if linear:
        asset.actuators["transmission"] = SimpleNamespace(
            cfg=SimpleNamespace(command_mode="linear_position"),
            joint_indices=[1, 3],
            compute_control_state=Mock(side_effect=lambda q: (0.3 + 0.01 * q, None)),
        )
    term = schaeffler_events.ResetFromMotion(cfg, env)
    before_root, before_q = roots.clone(), asset.data.joint_pos.clone()
    selected = torch.tensor([2, 0])
    term(env, selected, **cfg.params)
    frames = term._frame_ids[selected]
    torch.testing.assert_close(roots[1], before_root[1])
    torch.testing.assert_close(asset.data.joint_pos[1], before_q[1])
    torch.testing.assert_close(roots[selected, :2], before_root[selected, :2])
    torch.testing.assert_close(roots[selected, 2], term._root_state[frames, 2] + env.scene.env_origins[selected, 2])
    torch.testing.assert_close(yaw_quat(roots[selected, 3:7]), yaw_quat(before_root[selected, 3:7]))
    for start in (7, 10):
        torch.testing.assert_close(
            quat_apply_inverse(roots[selected, 3:7], roots[selected, start : start + 3]),
            quat_apply_inverse(term._root_state[frames, 3:7], term._root_state[frames, start : start + 3]),
        )
    torch.testing.assert_close(asset.data.joint_pos[selected][:, [3, 1]], term._joint_pos[frames])
    torch.testing.assert_close(asset.data.joint_vel[selected][:, [3, 1]], term._joint_vel[frames])
    torch.testing.assert_close(asset.data.joint_pos[:, [0, 2]], before_q[:, [0, 2]])
    # Alignment is deferred until after the native action/command manager resets.
    assert (command.vel_command_b[:, 0] == 5.0).all()
    asset.set_joint_position_target.assert_not_called()
    term.reset(selected)
    torch.testing.assert_close(command.vel_command_b[selected, 0], term._root_state[frames, 7].clamp(3.0, 6.0))
    assert command.vel_command_b[1, 0] == 5.0
    expected = asset.data.joint_pos[selected].clone()
    if linear:
        expected[:, [1, 3]] = 0.3 + 0.01 * expected[:, [1, 3]]
    torch.testing.assert_close(asset.set_joint_position_target.call_args.args[0], expected)
    torch.testing.assert_close(asset.set_joint_velocity_target.call_args.args[0], torch.zeros(2, 2))
    assert asset.set_joint_velocity_target.call_args.kwargs["joint_ids"] == [3, 1]
    assert env.extras["log"]["Reset/reference_fraction"] == 1.0
    assert env.extras["log"]["Reset/reference_rejected_fraction"] == 0.0
    loader.assert_called_once_with("motion.json", ["a", "b"])
    term.reset(selected)
    asset.set_joint_position_target.assert_called_once()
    env.sim.step.assert_not_called()


@pytest.mark.parametrize("disabled", ("missing_motion", "zero_probability", "empty_selection"))
def test_ppo_reference_reset_can_be_disabled_without_loading_any_motion(reference_reset_env, disabled):
    env, asset, _, _, cfg, loader = reference_reset_env
    if disabled == "missing_motion":
        cfg.params["motion_file"] = None
    elif disabled == "zero_probability":
        cfg.params["reference_probability"] = 0.0
    ids = torch.tensor([], dtype=torch.long) if disabled == "empty_selection" else None
    term = schaeffler_events.ResetFromMotion(cfg, env)
    term(env, ids, **cfg.params)
    term.reset(ids)
    loader.assert_not_called()
    asset.write_root_link_state_to_sim.assert_not_called()
    asset.write_joint_state_to_sim.assert_not_called()
    asset.set_joint_position_target.assert_not_called()


def test_reference_reset_rejects_limits_and_clearance_fallback_without_relabeling_them(reference_reset_env):
    env, asset, _, command, cfg, _ = reference_reset_env
    asset.data.soft_joint_pos_limits[0, 3] = 0.0
    asset.data.joint_vel_limits[1, 1] = 0.0
    term = schaeffler_events.ResetFromMotion(cfg, env)
    term(env, None, **cfg.params)
    torch.testing.assert_close(term._frame_ids[:2], torch.tensor([-1, -1]))
    assert term._frame_ids[2] >= 0
    # Emulate the following foot-clearance guard restoring a rejected pose.
    asset.data.joint_pos[2] = 0.0
    asset.data.joint_vel[2] = 0.0
    term.reset()
    assert (term._frame_ids == -1).all()
    assert env.extras["log"]["Reset/reference_fraction"] == 0.0
    assert env.extras["log"]["Reset/reference_rejected_fraction"] == 1.0
    assert (command.vel_command_b[:, 0] == 5.0).all()
    asset.set_joint_position_target.assert_not_called()


def test_reference_reset_mixes_standing_and_motion_and_does_not_hide_bad_paths(reference_reset_env):
    env, asset, roots, _, cfg, loader = reference_reset_env
    cfg.params["reference_probability"] = 0.5
    term = schaeffler_events.ResetFromMotion(cfg, env)
    before = roots.clone()
    torch.manual_seed(1)
    expected = torch.rand(3) < 0.5
    torch.manual_seed(1)
    term(env, None, **cfg.params)
    torch.testing.assert_close(term._frame_ids >= 0, expected)
    torch.testing.assert_close(roots[~expected], before[~expected])
    loader.side_effect = FileNotFoundError("invalid supplied motion file")
    term = schaeffler_events.ResetFromMotion(cfg, env)
    with pytest.raises(FileNotFoundError, match="invalid supplied"):
        term(env, None, **cfg.params)


def test_reference_reset_samples_only_limit_admissible_phases(reference_reset_env):
    env, _, _, _, cfg, loader = reference_reset_env
    loader.return_value.joint_pos[1, 0] = 1.5
    term = schaeffler_events.ResetFromMotion(cfg, env)
    term(env, None, **cfg.params)
    torch.testing.assert_close(term._frame_ids, torch.zeros(3, dtype=torch.long))
    term.reset()
    assert env.extras["log"]["Reset/reference_fraction"] == 1.0


@pytest.mark.parametrize("probability", (-0.1, 1.1))
def test_reference_reset_rejects_invalid_probability(reference_reset_env, probability):
    env, _, _, _, cfg, _ = reference_reset_env
    cfg.params["reference_probability"] = probability
    term = schaeffler_events.ResetFromMotion(cfg, env)
    with pytest.raises(ValueError, match="reference_probability"):
        term(env, None, **cfg.params)


@pytest.fixture
def clearance_env():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Robot")
    for name in ("right_foot", "left_foot"):
        UsdGeom.Xform.Define(stage, f"/Robot/{name}")
        owner = UsdGeom.Xform.Define(stage, f"/Robot/{name}/collision").GetPrim()
        UsdPhysics.CollisionAPI.Apply(owner)
        cube = UsdGeom.Cube.Define(stage, f"/Robot/{name}/collision/shape")
        cube.CreateSizeAttr(0.2)
    poses = torch.zeros(3, 3, 7)
    poses[..., 3] = 1.0
    poses[:, :, 2] = torch.tensor([0.08, 0.2, 0.095]).unsqueeze(1)
    roots = torch.zeros(3, 7)
    roots[:, 2], roots[:, 3] = 1.0, 1.0
    defaults = torch.cat((roots.clone(), torch.zeros(3, 6)), dim=1)
    defaults[:, 2] = 1.13
    asset = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/Robot"),
        actuators={},
        data=SimpleNamespace(
            body_link_pose_w=poses,
            root_link_pose_w=roots,
            default_root_state=defaults,
            default_joint_pos=torch.zeros(3, 4),
            default_joint_vel=torch.zeros(3, 4),
            joint_pos=torch.randn(3, 4),
            joint_vel=torch.randn(3, 4),
        ),
        write_root_pose_to_sim=Mock(),
        write_root_velocity_to_sim=Mock(),
        write_joint_state_to_sim=Mock(),
        set_joint_position_target=Mock(),
        set_joint_velocity_target=Mock(),
    )

    def write_pose(value, env_ids):
        delta = value[:, :3] - roots[env_ids, :3]
        poses[env_ids, :, :3] += delta.unsqueeze(1)
        roots[env_ids] = value

    asset.write_root_pose_to_sim.side_effect = write_pose
    scene = MagicMock()
    scene.stage = stage
    scene.env_origins = torch.zeros(3, 3)
    scene.__getitem__.side_effect = {
        "robot": asset,
        "terrain": SimpleNamespace(cfg=SimpleNamespace(terrain_type="plane")),
    }.__getitem__
    env = SimpleNamespace(scene=scene, num_envs=3, device="cpu", extras={}, sim=Mock())
    selection = SceneEntityCfg("robot", body_names=["right_foot", "left_foot"], body_ids=[2, 0])
    cfg = EventTermCfg(
        func=schaeffler_events.ResetRootHeightForFootClearance,
        mode="reset",
        params={
            "asset_cfg": selection,
            "min_clearance": 0.005,
            "max_lift": 0.1,
        },
    )
    return env, asset, cfg


def test_collision_bounds_ignore_visuals_disabled_colliders_and_include_local_transforms():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/foot").GetPrim()
    parent = UsdGeom.Xform.Define(stage, "/foot/collision")
    parent.AddTranslateOp().Set((0.0, 0.0, -0.02))
    UsdPhysics.CollisionAPI.Apply(parent.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/foot/collision/shape")
    cube.CreateSizeAttr(0.2)
    UsdGeom.Cube.Define(stage, "/foot/visual_only").CreateSizeAttr(100.0)
    disabled = UsdGeom.Cube.Define(stage, "/foot/disabled")
    disabled.CreateSizeAttr(100.0)
    UsdPhysics.CollisionAPI.Apply(disabled.GetPrim()).CreateCollisionEnabledAttr(False)
    corners = schaeffler_events._collision_box_corners(body)
    np.testing.assert_allclose(corners.min(axis=0), [-0.1, -0.1, -0.12], atol=1.0e-7)
    np.testing.assert_allclose(corners.max(axis=0), [0.1, 0.1, 0.08], atol=1.0e-7)
    with pytest.raises(ValueError, match="No enabled foot collision geometry"):
        schaeffler_events._collision_box_corners(UsdGeom.Xform.Define(stage, "/empty").GetPrim())


@pytest.mark.parametrize("env_ids", (None, torch.tensor([2, 0]), torch.tensor([], dtype=torch.long)))
def test_reset_clearance_only_lifts_selected_roots_and_preserves_joint_state(clearance_env, env_ids):
    env, asset, cfg = clearance_env
    term = schaeffler_events.ResetRootHeightForFootClearance(cfg, env)
    before_q, before_qd = asset.data.joint_pos.clone(), asset.data.joint_vel.clone()
    term(env, env_ids, **cfg.params)
    if env_ids is not None and len(env_ids) == 0:
        asset.write_root_pose_to_sim.assert_not_called()
        return
    torch.testing.assert_close(asset.data.root_link_pose_w[:, 2], torch.tensor([1.025, 1.0, 1.01]))
    torch.testing.assert_close(asset.data.joint_pos, before_q)
    torch.testing.assert_close(asset.data.joint_vel, before_qd)
    asset.write_joint_state_to_sim.assert_not_called()
    asset.write_root_velocity_to_sim.assert_not_called()
    env.sim.step.assert_not_called()
    assert term._metrics["Reset/nominal_pose_fallback_fraction"] == 0.0
    # Event application logs would be discarded by ManagerBasedRLEnv; the reset hook must publish them later.
    env.extras["log"] = {"unrelated": 7.0}
    term.reset(env_ids)
    assert env.extras["log"]["unrelated"] == 7.0
    assert env.extras["log"]["Reset/foot_clearance_min_m"] == pytest.approx(0.005, abs=1.0e-6)
    assert env.extras["log"]["Reset/root_lift_max_m"] == pytest.approx(0.025, abs=1.0e-6)
    # Repeat at the same simulation tick after a fresh pose write.
    roots = asset.data.root_link_pose_w[[0]].clone()
    roots[:, 2] -= 0.01
    asset.write_root_pose_to_sim(roots, env_ids=torch.tensor([0]))
    term(env, torch.tensor([0]), **cfg.params)
    assert term._metrics["Reset/root_lift_max_m"] == pytest.approx(0.01, abs=1.0e-6)


def test_reset_clearance_includes_foot_tilt_and_not_just_ankle_height(clearance_env):
    env, asset, cfg = clearance_env
    term = schaeffler_events.ResetRootHeightForFootClearance(cfg, env)
    zero = torch.zeros(1)
    asset.data.body_link_pose_w[0, 2, 3:] = quat_from_euler_xyz(zero, torch.tensor([torch.pi / 4]), zero)[0]
    term(env, torch.tensor([0]), **cfg.params)
    expected_lift = 0.005 + 0.1 * 2**0.5 - 0.08
    assert asset.data.root_link_pose_w[0, 2] == pytest.approx(1.0 + expected_lift, abs=1.0e-6)


def test_reset_clearance_uses_bounded_nominal_fallback_and_rejects_unsafe_default(clearance_env):
    env, asset, cfg = clearance_env
    term = schaeffler_events.ResetRootHeightForFootClearance(cfg, env)
    roots = asset.data.root_link_pose_w[[0]].clone()
    roots[:, 2] -= 0.2
    asset.write_root_pose_to_sim(roots, env_ids=torch.tensor([0]))
    term(env, torch.tensor([0]), **cfg.params)
    assert term._metrics["Reset/nominal_pose_fallback_fraction"] == 1.0
    assert asset.data.root_link_pose_w[0, 2] == pytest.approx(1.13)
    asset.write_joint_state_to_sim.assert_called_once()
    torch.testing.assert_close(asset.write_joint_state_to_sim.call_args.kwargs["env_ids"], torch.tensor([0]))
    asset.data.default_root_state[0, 2] = 0.5
    roots[:, 2] = 0.5
    asset.write_root_pose_to_sim(roots, env_ids=torch.tensor([0]))
    with pytest.raises(RuntimeError, match="Unsafe Schaeffler reset.*more than 0.1 m lift"):
        term(env, torch.tensor([0]), **cfg.params)


def test_reset_clearance_retries_invalid_display_ik_without_hiding_it_by_lifting(clearance_env):
    env, asset, cfg = clearance_env
    validity = torch.tensor([[False], [True], [True]])
    asset.actuators["transmission"] = SimpleNamespace(display_joint_names=["rod"], display_joint_ik_valid=validity)
    term = schaeffler_events.ResetRootHeightForFootClearance(cfg, env)
    with patch.object(
        schaeffler_events, "reset_bipedal_leg_displays", side_effect=lambda *args: validity.fill_(True)
    ) as sync:
        term(env, torch.tensor([0]), **cfg.params)
    sync.assert_called_once()
    assert term._metrics["Reset/nominal_pose_fallback_fraction"] == 1.0
    validity[0] = False
    with patch.object(schaeffler_events, "reset_bipedal_leg_displays"):
        with pytest.raises(RuntimeError, match="invalid display IK"):
            term(env, torch.tensor([0]), **cfg.params)


def test_reset_clearance_terrain_bound_catches_interior_bumps_and_missing_foot_hits(clearance_env):
    env, asset, cfg = clearance_env
    term = schaeffler_events.ResetRootHeightForFootClearance(cfg, env)
    # A tiny raised triangle strictly inside the foot: corner-only rays would miss it.
    vertices = np.array(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-0.01, -0.01, 0.03], [0.01, -0.01, 0.03], [0, 0.01, 0.03]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int32)
    term._terrain_mesh = convert_to_warp_mesh(vertices, faces, device="cpu")
    env.scene.env_origins[:, 2] = -10.0  # Must not be used as ground height.
    term(env, torch.tensor([0]), **cfg.params)
    assert term._metrics["Reset/root_lift_max_m"] == pytest.approx(0.055, abs=1.0e-6)
    asset.data.body_link_pose_w[0, 2, 0] = 5.0  # Only one foot is outside the mesh.
    assert not torch.isfinite(term._clearance(torch.tensor([0]))).all()
    with pytest.raises(RuntimeError, match="missing terrain"):
        term(env, torch.tensor([0]), **cfg.params)


@pytest.mark.parametrize("suffix", ("-Linear", "-Linear-Fast", "-Linear-AMP", "-Linear-AMP-Fast"))
@pytest.mark.parametrize("play", (False, True))
def test_linear_registrations_and_unchanged_observation_contract(suffix, play):
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{suffix}{'-Play' if play else ''}-v0"
    assert ".config.linear_env_cfg:" in gym.spec(task).kwargs["env_cfg_entry_point"]
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    cfg.validate()
    assert "linear" in agent.experiment_name
    assert cfg.scene.num_envs == (1 if play else 64)
    action = cfg.actions.actuator_pos
    assert action.class_type is SchaefflerLinearPositionAction
    assert action.joint_names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
    assert action.linear_actuator_names == TRANSMISSION_NAMES
    assert action.transmission_names == (() if "Fast" in suffix else TRANSMISSION_NAMES)
    assert (cfg.events.reset_displays is None) == ("Fast" in suffix)
    original = load_cfg_from_registry(task.replace("-Linear", ""), "env_cfg_entry_point")
    assert cfg.observations.to_dict() == original.observations.to_dict()
    assert cfg.commands.to_dict() == original.commands.to_dict()
    assert cfg.rewards.to_dict() == original.rewards.to_dict()


@pytest.mark.parametrize("linear", (False, True))
@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("amp", (False, True))
@pytest.mark.parametrize("play", (False, True))
def test_delayed_friction_task_registration_preserves_control_and_training_contracts(linear, fast, amp, play):
    prefix = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{'-Linear' if linear else ''}"
    suffix = f"{'-AMP' if amp else ''}{'-Fast' if fast else ''}{'-Play' if play else ''}-v0"
    task, baseline_task = f"{prefix}-Delayed-Friction{suffix}", f"{prefix}{suffix}"
    module = "linear_delayed_friction_env_cfg" if linear else "rotary_delayed_friction_env_cfg"
    assert f".config.{module}:" in gym.spec(task).kwargs["env_cfg_entry_point"]
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    baseline = load_cfg_from_registry(baseline_task, "env_cfg_entry_point")
    cfg.validate()
    robot_cfg = {
        (False, False): SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG,
        (False, True): SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG,
        (True, False): SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
        (True, True): SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
    }[linear, fast]
    assert cfg.scene.robot.to_dict() == robot_cfg.replace(prim_path="{ENV_REGEX_NS}/Robot").to_dict()
    assert cfg.scene.robot is not robot_cfg
    actual, expected = cfg.to_dict(), baseline.to_dict()
    actual["scene"]["robot"] = expected["scene"]["robot"]
    # Same actions/units, observations, AMP features, reset/sync policy, rewards and simulation settings.
    assert actual == expected
    assert cfg.sim.dt == 0.001 and cfg.decimation == 10
    for name in ("hip_roll_yaw", *TRANSMISSION_NAMES):
        assert cfg.scene.robot.actuators[name].min_delay == 4
        assert cfg.scene.robot.actuators[name].max_delay == 16
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    baseline_agent = load_cfg_from_registry(baseline_task, "rsl_rl_cfg_entry_point")
    # Follow train/play's version adapter; generic validate() rejects deprecated placeholder fields.
    installed_version = version("rsl-rl-lib")
    agent = handle_deprecated_rsl_rl_cfg(agent, installed_version)
    baseline_agent = handle_deprecated_rsl_rl_cfg(baseline_agent, installed_version)
    experiment, algorithm = baseline_agent.experiment_name.rsplit("_", 1)
    assert agent.experiment_name == f"{experiment}_delayed_friction_{algorithm}"
    actual, expected = agent.to_dict(), baseline_agent.to_dict()
    actual["experiment_name"] = expected["experiment_name"]
    assert actual == expected
    if amp:
        assert Path(agent.algorithm.amp_cfg.motion_file).is_file()


def test_four_config_families_have_complete_registrations_and_distinct_training_logs():
    tasks = sorted(
        task
        for task in gym.registry
        if task.startswith("Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg") and "-Drive-Feedback" not in task
    )
    assert len(tasks) == 32  # Four families x full/fast x PPO/AMP x train/play.
    experiments = []
    for task in tasks:
        if "-Play-" not in task:
            agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
            play_agent = load_cfg_from_registry(task.replace("-v0", "-Play-v0"), "rsl_rl_cfg_entry_point")
            assert agent.to_dict() == play_agent.to_dict()
            experiments.append(agent.experiment_name)
    assert len(set(experiments)) == 16


@pytest.mark.parametrize(
    "flat_task",
    sorted(
        task
        for task in gym.registry
        if task.startswith("Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg") and "-Drive-Feedback" not in task
    ),  # Encoder validation profiles are flat-only and tested separately.
)
def test_rough_profiles_and_randomization_preserve_control_contract(flat_task):
    rough_task = flat_task.replace("Velocity-Flat", "Velocity-Rough")
    flat = load_cfg_from_registry(flat_task, "env_cfg_entry_point")
    rough = load_cfg_from_registry(rough_task, "env_cfg_entry_point")
    rough.validate()
    play = "-Play-" in flat_task
    for name in ("robot", "contact_forces"):
        assert getattr(flat.scene, name).to_dict() == getattr(rough.scene, name).to_dict()
    for name in ("observations", "actions", "commands", "events"):
        assert getattr(flat, name).to_dict() == getattr(rough, name).to_dict()
    assert flat.scene.terrain.terrain_type == "plane" and flat.scene.height_scanner is None
    assert rough.scene.terrain.terrain_type == "generator"
    assert rough.scene.height_scanner.update_period == pytest.approx(0.01)
    assert rough.scene.height_scanner.mesh_prim_paths == ["/World/ground"]
    generator = rough.scene.terrain.terrain_generator
    assert sum(terrain.proportion for terrain in generator.sub_terrains.values()) == pytest.approx(1.0)
    assert len(generator.sub_terrains) == 5
    assert generator.curriculum is not play
    assert rough.scene.terrain.max_init_terrain_level == (None if play else 0)
    assert (rough.curriculum.terrain_levels is None) is play
    assert rough.terminations.terrain_bounds.time_out
    for term in (rough.rewards.base_height, rough.rewards.feet_regulation, rough.terminations.low_height):
        assert term.params["sensor_cfg"].name == "height_scanner"
    flat_agent = load_cfg_from_registry(flat_task, "rsl_rl_cfg_entry_point")
    rough_agent = load_cfg_from_registry(rough_task, "rsl_rl_cfg_entry_point")
    prefix, algorithm = flat_agent.experiment_name.rsplit("_", 1)
    assert rough_agent.experiment_name == f"{prefix}_rough_{algorithm}"
    assert rough_agent.algorithm.to_dict() == flat_agent.algorithm.to_dict()
    if play:
        for name in ("physics_material", "joint_zero", "base_com", "push_robot"):
            assert getattr(rough.events, name) is None
    else:
        assert rough.events.physics_material.params["make_consistent"]
        assert rough.events.base_com.params["asset_cfg"].body_names == "base_link"
        assert rough.events.push_robot.interval_range_s == (1.0, 3.0)
        zero = rough.events.joint_zero
        assert zero.mode == "startup"
        assert zero.params["asset_cfg"].joint_names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
        assert zero.params["action_name"] == ("actuator_pos" if "-Linear" in flat_task else "joint_pos")
        assert zero.params["position_range"] == (-0.01, 0.01)


def test_terrain_height_termination_uses_local_ground_and_finite_hit_fallback(reward_env):
    sensor_cfg = SceneEntityCfg("height_scanner")
    reward_env.scene.env_origins[2, 2] = 2.0
    reward_env.scene.sensors["height_scanner"] = SimpleNamespace(
        data=SimpleNamespace(ray_hits_w=torch.tensor([[[0.0, 0.0, 0.0]], [[0.0, 0.0, 3.0]], [[0.0, 0.0, torch.inf]]]))
    )
    actual = schaeffler_terminations.root_height_below_minimum(reward_env, 0.55, sensor_cfg=sensor_cfg)
    torch.testing.assert_close(actual, torch.tensor([False, True, True]))
    reward_env.scene.env_origins += torch.tensor([0.0, 0.0, 5.0])
    reward_env.scene["robot"].data.root_pos_w += torch.tensor([0.0, 0.0, 5.0])
    reward_env.scene.sensors["height_scanner"].data.ray_hits_w += torch.tensor([0.0, 0.0, 5.0])
    torch.testing.assert_close(
        schaeffler_terminations.root_height_below_minimum(reward_env, 0.55, sensor_cfg=sensor_cfg), actual
    )


@pytest.mark.parametrize("linear", (False, True))
def test_joint_zero_randomization_preserves_displays_units_order_and_partial_resets(linear):
    transmission = SimpleNamespace(
        cfg=SimpleNamespace(command_mode="linear_position", output_joint_names=["pitch", "roll"]),
        joint_indices=[1, 0],
        length_limit=torch.tensor([[0.2, 0.4], [0.25, 0.45]]),
        compute_control_state=lambda q: (torch.stack((0.3 + q[:, 1] * 0.02, 0.32 - q[:, 0] * 0.03), dim=-1), None),
    )
    asset = SimpleNamespace(
        num_joints=4,
        find_joints=Mock(return_value=([2, 0, 1], ["hip", "pitch", "roll"])),
        data=SimpleNamespace(
            default_joint_pos=torch.tensor([[-0.25, 0.0, 0.15, 99.0]]).repeat(2, 1),
            soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0], [-1.0, 1.0], [-0.2, 0.2], [-1.0, 1.0]]]).repeat(2, 1, 1),
        ),
        actuators={"ankle": transmission},
        set_joint_position_target=Mock(),
    )
    env = SimpleNamespace(scene={"robot": asset}, device="cpu", num_envs=2)
    action_cfg = (SchaefflerLinearPositionActionCfg if linear else SchaefflerJointPositionActionCfg)(
        asset_name="robot", joint_names=["hip", "pitch", "roll"], preserve_order=True, scale=1.0
    )
    if linear:
        action_cfg.linear_actuator_names = ("ankle",)
    action = action_cfg.class_type(action_cfg, env)
    env.action_manager = SimpleNamespace(get_term=Mock(return_value=action))
    params = {
        "asset_cfg": SceneEntityCfg("robot", joint_ids=[2, 0, 1]),
        "action_name": "actuator_pos" if linear else "joint_pos",
        "position_range": (0.1, 0.1),
    }
    event = schaeffler_events.RandomizeJointDefaultPosition(
        EventTermCfg(func=schaeffler_events.RandomizeJointDefaultPosition, mode="startup", params=params), env
    )
    nominal = asset.data.default_joint_pos.clone()
    for _ in range(2):
        event(env, torch.tensor([1]), **params)
        torch.testing.assert_close(asset.data.default_joint_pos[0], nominal[0])
        torch.testing.assert_close(asset.data.default_joint_pos[1], torch.tensor([-0.15, 0.1, 0.2, 99.0]))
    expected = asset.data.default_joint_pos[:, [2, 0, 1]].clone()
    if linear:
        expected[:, 1:] = transmission.compute_control_state(asset.data.default_joint_pos[:, [1, 0]])[0]
    action.process_actions(torch.zeros(2, 3))
    torch.testing.assert_close(action.processed_actions, expected)
    if linear:
        action.reset(torch.tensor([1]))
        torch.testing.assert_close(action.processed_actions[1], expected[1])
    event(env, None, **params)
    torch.testing.assert_close(asset.data.default_joint_pos[0], asset.data.default_joint_pos[1])
    torch.testing.assert_close(asset.data.default_joint_pos[:, 3], nominal[:, 3])
    env.action_manager.get_term.assert_called_with(params["action_name"])


def test_linear_profiles_share_tuning_without_changing_output_position_profiles():
    full, fast = SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG, SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG
    for name in TRANSMISSION_NAMES:
        previous = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.actuators[name]
        current = full.actuators[name]
        assert previous.command_mode == "output_joint_position"
        assert previous.linear_stiffness is None and previous.linear_damping is None
        assert current.command_mode == "linear_position"
        for gain in (current.linear_stiffness, current.linear_damping):
            tensor = torch.as_tensor(gain)
            if tensor.ndim == 2:
                assert torch.all(torch.linalg.eigvalsh(tensor) > 0.0)
            else:
                assert torch.all(tensor > 0.0)
        assert current.force_limit == previous.force_limit
        assert current.output_torque_limit == previous.output_torque_limit
        for field in fields(fast.actuators[name]):
            if field.name != "class_type":
                assert getattr(current, field.name) == getattr(fast.actuators[name], field.name)
    for name in ("hip_roll_yaw", "display_joints"):
        assert full.actuators[name].to_dict() == SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.actuators[name].to_dict()


@pytest.mark.parametrize(
    "robot_cfg",
    [
        SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG,
        SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG,
        SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
        SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
    ],
)
@pytest.mark.parametrize("side", ["right", "left"])
def test_linear_ankle_matrix_gains_match_nominal_rotary_impedance(robot_cfg, side):
    cfg = robot_cfg.actuators[f"{side}_ankle"].copy()
    model = cfg.class_type(cfg, joint_names=cfg.joint_names_expr, joint_ids=[0, 1], num_envs=1, device="cpu")
    position = torch.tensor([[robot_cfg.init_state.joint_pos[name] for name in cfg.joint_names_expr]])
    torch.testing.assert_close(position, torch.tensor([[-0.25, 0.0]]))
    jacobian = torch.stack(
        [model.compute_control_state(position, basis[None])[1][0] for basis in torch.eye(2)], dim=-1
    ).double()
    for gain, rotary_gain in ((model.linear_stiffness, 20.0), (model.linear_damping, 1.0)):
        assert gain.shape == (2, 2) and gain[0, 1] < 0.0
        torch.testing.assert_close(gain, gain.T)
        expected = rotary_gain * torch.eye(2, dtype=torch.float64)
        torch.testing.assert_close(jacobian.T @ gain.double() @ jacobian, expected, rtol=2.0e-6, atol=2.0e-5)


@pytest.mark.parametrize("name", TRANSMISSION_NAMES)
def test_display_speed_limits_cover_output_velocity_box(name):
    """Bound sampled display Jacobian rows over the entire position/velocity box."""
    cfg = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.actuators[name].copy()
    width = len(cfg.joint_names_expr)
    limits = [cfg.output_joint_limit] if width == 1 else [cfg.pitch_limit, cfg.roll_limit]
    axes = [torch.linspace(lower, upper, 4097 if width == 1 else 129) for lower, upper in limits]
    positions = torch.cartesian_prod(*axes).reshape(-1, width)
    speed = cfg.velocity_limit_sim
    corners = torch.cartesian_prod(*[torch.tensor([-speed, speed])] * width).reshape(-1, width)
    velocities = corners.repeat_interleave(len(positions), dim=0)
    positions = positions.repeat(len(corners), 1)
    actuator = cfg.class_type(
        cfg, joint_names=cfg.joint_names_expr, joint_ids=list(range(width)), num_envs=len(positions), device="cpu"
    )
    actuator.compute_actuator_state(positions, velocities)
    names, _, target_velocities = actuator.get_display_joint_state()
    display_cfg = SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.actuators["display_joints"].copy()
    display = display_cfg.class_type(
        display_cfg,
        joint_names=display_cfg.joint_names_expr,
        joint_ids=list(range(len(display_cfg.joint_names_expr))),
        num_envs=1,
        device="cpu",
    )
    ids = [display.joint_names.index(joint) for joint in names]
    peak = target_velocities.abs().amax(dim=0)
    cap = display.velocity_limit_sim[0, ids]
    print(f"{name}: display names={names}, peak={peak.tolist()}, cap={cap.tolist()}")
    assert torch.isfinite(target_velocities).all()
    assert actuator.display_joint_ik_valid.all()
    assert torch.all(1.2 * peak <= cap)


@pytest.mark.parametrize("original,delayed", _DELAYED_FRICTION_PROFILES)
def test_locomotion_drive_gains_are_explicit_in_all_profiles(original, delayed):
    for robot_cfg in (original, delayed):
        selected_joints = []
        for name, cfg in robot_cfg.actuators.items():
            width = len(cfg.joint_names_expr)
            actuator = cfg.class_type(
                cfg.copy(),
                joint_names=cfg.joint_names_expr,
                joint_ids=list(range(width)),
                num_envs=1,
                device="cpu",
                stiffness=45000.0,
                damping=45.0,
            )
            selected_joints.extend(actuator.joint_names)
            if name == "hip_roll_yaw":
                torch.testing.assert_close(actuator.stiffness, torch.full((1, 4), 200.0))
                torch.testing.assert_close(actuator.damping, torch.full((1, 4), 20.0))
            elif name == "display_joints":
                for index, joint in enumerate(actuator.joint_names):
                    kp, kd = (20000.0, 200.0) if joint.endswith("_pres_jnt") else (5000.0, 50.0)
                    assert actuator.stiffness[0, index] == kp
                    assert actuator.damping[0, index] == kd
            else:
                # Transmission PD is evaluated in software; disable parallel PhysX PD.
                assert torch.all(actuator.stiffness == 0.0) and torch.all(actuator.damping == 0.0)
                if cfg.command_mode == "linear_position":
                    if name.endswith("_hip_pitch"):
                        kp, kd = 20000.0, 2000.0
                    elif name.endswith("_knee_pitch"):
                        kp, kd = 100000.0, 10000.0
                    else:
                        kp = [[8294.43, -3207.92], [-3207.92, 8295.48]]
                        kd = [[414.7215, -160.396], [-160.396, 414.774]]
                    assert torch.all(actuator.linear_stiffness == torch.tensor(kp))
                    assert torch.all(actuator.linear_damping == torch.tensor(kd))
                    assert torch.all(actuator.output_joint_stiffness == 0.0)
                    assert torch.all(actuator.output_joint_damping == 0.0)
                else:
                    kp, kd = (20.0, 1.0) if name.endswith("_ankle") else (200.0, 20.0)
                    assert torch.all(actuator.output_joint_stiffness == kp)
                    assert torch.all(actuator.output_joint_damping == kd)
        assert len(selected_joints) == len(set(selected_joints)) == 44


@pytest.mark.parametrize("original,delayed", _DELAYED_FRICTION_PROFILES)
def test_locomotion_output_speed_limits_override_usd_in_all_profiles(original, delayed):
    for robot_cfg in (original, delayed):
        for name in ("hip_roll_yaw", *TRANSMISSION_NAMES):
            cfg = robot_cfg.actuators[name].copy()
            assert cfg.velocity_limit_sim == 20.0
            width = len(cfg.joint_names_expr)
            actuator = cfg.class_type(
                cfg,
                joint_names=cfg.joint_names_expr,
                joint_ids=list(range(width)),
                num_envs=1,
                device="cpu",
                stiffness=40.0,
                damping=4.0,
                velocity_limit=1000.0,
            )
            expected = torch.full((1, width), 20.0)
            torch.testing.assert_close(actuator.velocity_limit_sim, expected)
            torch.testing.assert_close(actuator.velocity_limit, expected)


@pytest.mark.parametrize("original,delayed", _DELAYED_FRICTION_PROFILES)
def test_delayed_friction_profiles_only_add_drive_dynamics(original, delayed):
    delayed.replace(prim_path="/World/Robot").validate()
    assert delayed.spawn is not original.spawn
    assert delayed.init_state is not original.init_state
    expected, actual = original.to_dict(), delayed.to_dict()
    for name in ("hip_roll_yaw", *TRANSMISSION_NAMES):
        previous, current = original.actuators[name], delayed.actuators[name]
        expected_type = (
            actuators.DelayedFrictionImplicitActuatorCfg
            if name == "hip_roll_yaw"
            else getattr(actuators, f"Delayed{type(previous).__name__}")
        )
        assert type(current) is expected_type
        assert current.class_type is expected_type.class_type
        assert not hasattr(previous, "min_delay") and not hasattr(previous, "friction_model")
        assert current.joint_names_expr is not previous.joint_names_expr
        options = actual["actuators"][name]
        assert options.pop("min_delay") == 4
        assert options.pop("max_delay") == 16
        assert options.pop("friction_model") == {
            "coulomb_effort": 6.0 if name == "hip_roll_yaw" else 10.0,
            "viscous_coefficient": 0.1,
            "activation_velocity": 0.01,
        }
        options["class_type"] = expected["actuators"][name]["class_type"]
    # All other fields, including display drives, command modes, geometry and gains, are identical.
    assert actual == expected
    assert len({id(delayed.actuators[name].friction_model) for name in ("hip_roll_yaw", *TRANSMISSION_NAMES)}) == 7


@pytest.mark.parametrize("original,delayed", _DELAYED_FRICTION_PROFILES)
def test_delayed_friction_profiles_execute_with_sampled_lags_and_current_friction(original, delayed):
    for name in ("hip_roll_yaw", *TRANSMISSION_NAMES):
        cfg = delayed.actuators[name].copy()
        names = cfg.joint_names_expr
        # Stand-ins for inherited USD gains on the implicit hip roll/yaw drives.
        actuator = cfg.class_type(
            cfg,
            joint_names=names,
            joint_ids=list(range(len(names))),
            num_envs=3,
            device="cpu",
            stiffness=40.0,
            damping=4.0,
        )
        actuator.reset()
        lags = actuator.command_delay_steps.clone()
        assert torch.all((lags >= 4) & (lags <= 16))
        for buffer in (actuator.velocities_delay_buffer, actuator.efforts_delay_buffer):
            torch.testing.assert_close(buffer.time_lags, lags)
        q = torch.tensor([[delayed.init_state.joint_pos[joint] for joint in names]]).repeat(3, 1)
        zero = torch.zeros_like(q)
        nominal = q if name == "hip_roll_yaw" else actuator.compute_control_state(q)[0]
        delta = 0.001 if getattr(cfg, "command_mode", None) == "linear_position" else 0.02
        for step in range(cfg.max_delay + 2):
            command = nominal.clone() if step == 0 else nominal + delta
            result = actuator.compute(ArticulationActions(command, zero.clone(), zero.clone()), q, zero)
            assert torch.isfinite(result.joint_efforts).all()
            mature = step > lags
            if name == "hip_roll_yaw":
                torch.testing.assert_close(result.joint_positions, nominal + mature[:, None] * delta)
            else:
                torch.testing.assert_close(result.joint_efforts.abs().amax(dim=-1) > 1.0e-5, mature)
            torch.testing.assert_close(actuator.friction_effort, zero)
        # Feedback friction changes immediately, independently of the delayed target.
        velocity = torch.tensor([[0.0], [1.0], [-1.0]]).expand_as(q)
        result = actuator.compute(ArticulationActions(nominal + delta, zero.clone(), zero.clone()), q, velocity)
        assert torch.isfinite(result.joint_efforts).all()
        torch.testing.assert_close(actuator.friction_effort[0], zero[0])
        torch.testing.assert_close(actuator.friction_effort[1], -actuator.friction_effort[2])
        assert actuator.friction_effort[1].abs().max() > 0.0
        torch.testing.assert_close(actuator.net_effort, actuator.motor_effort - actuator.friction_effort)


@pytest.mark.parametrize(
    "robot_cfg", (SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG, SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG)
)
def test_linear_zero_action_lengths_hold_nominal_model_pose(robot_cfg):
    for name in TRANSMISSION_NAMES:
        cfg = robot_cfg.actuators[name]
        names = cfg.joint_names_expr
        actuator = cfg.class_type(cfg, joint_names=names, joint_ids=list(range(len(names))), num_envs=1, device="cpu")
        q = torch.tensor([[robot_cfg.init_state.joint_pos[name] for name in names]])
        length, _ = actuator.compute_control_state(q)
        assert torch.isfinite(length).all() and (length > 0.0).all()
        result = actuator.compute(ArticulationActions(joint_positions=length.clone()), q, torch.zeros_like(q))
        torch.testing.assert_close(result.joint_efforts, torch.zeros_like(q), atol=1.0e-5, rtol=0.0)
        result = actuator.compute(ArticulationActions(joint_positions=length + 0.001), q, torch.zeros_like(q))
        assert torch.isfinite(result.joint_efforts).all()
        assert result.joint_efforts.abs().max() > 0.0


def test_linear_action_units_branch_order_partial_reset_and_display_sync():
    # Deliberately reverse the ankle's actuator-group order relative to policy order.
    linear = SimpleNamespace(
        cfg=SimpleNamespace(command_mode="linear_position", output_joint_names=["pitch", "roll"]),
        joint_names=["roll", "pitch"],
        joint_indices=[1, 0],
        length_limit=torch.tensor([[0.2, 0.4], [0.25, 0.45]]),
        compute_control_state=Mock(return_value=(torch.tensor([[0.3, 0.32], [0.3, 0.32]]), None)),
    )
    asset = SimpleNamespace(
        cfg=SimpleNamespace(auto_sync_display_joints=False),
        num_joints=4,
        find_joints=Mock(return_value=([2, 0, 1], ["hip", "pitch", "roll"])),
        data=SimpleNamespace(
            default_joint_pos=torch.tensor([[-0.25, 0.0, 0.15, 0.0]]).repeat(2, 1),
            soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0], [-1.0, 1.0], [-0.2, 0.2], [-1.0, 1.0]]]).repeat(2, 1, 1),
        ),
        actuators={"ankle": linear},
        set_joint_position_target=Mock(),
    )
    env = SimpleNamespace(scene={"robot": asset}, device="cpu", num_envs=2)
    cfg = SchaefflerLinearPositionActionCfg(
        asset_name="robot",
        joint_names=["hip", "pitch", "roll"],
        preserve_order=True,
        scale={"hip": 0.2, "pitch|roll": 0.01},
        linear_actuator_names=("ankle",),
        transmission_names=("ankle",),
    )
    action = SchaefflerLinearPositionAction(cfg, env)
    action.process_actions(torch.zeros(2, 3))
    nominal = torch.tensor([[0.15, 0.3, 0.32]]).repeat(2, 1)
    torch.testing.assert_close(action.processed_actions, nominal)
    action.process_actions(torch.tensor([[10.0, -100.0, 100.0]]).repeat(2, 1))
    torch.testing.assert_close(action.processed_actions, torch.tensor([[0.2, 0.2, 0.45]]).repeat(2, 1))
    module = "isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.actions"
    with patch(f"{module}.sync_parallel_transmission_display_joints") as sync:
        action.apply_actions()
        assert asset.set_joint_position_target.call_args.kwargs["joint_ids"] == [2, 1, 0]
        sync.assert_called_once()
        asset.cfg.auto_sync_display_joints = True
        action.apply_actions()
        sync.assert_called_once()
        asset.cfg.auto_sync_display_joints = False
        action.cfg.transmission_names = ()
        action.apply_actions()
        sync.assert_called_once()
    action.reset(torch.tensor([1]))
    torch.testing.assert_close(action.processed_actions[0], torch.tensor([0.2, 0.2, 0.45]))
    torch.testing.assert_close(action.processed_actions[1], nominal[1])
    torch.testing.assert_close(action.raw_actions[1], torch.zeros(3))
    torch.testing.assert_close(asset.set_joint_position_target.call_args.args[0], nominal[1:])
    action.reset()
    torch.testing.assert_close(action.processed_actions, nominal)


def test_collision_defaults_in_all_schaeffler_profiles():
    tasks = [
        task for task in gym.registry if re.fullmatch(r"Isaac-Velocity-(Flat|Rough)-Schaeffler-Bipedal-Leg.*", task)
    ]
    assert len(tasks) == 72
    for task in tasks:
        spawn = load_cfg_from_registry(task, "env_cfg_entry_point").scene.robot.spawn
        assert spawn.articulation_props.enabled_self_collisions is True, task
        assert spawn.func is schaeffler_locomotion.spawn_schaeffler_bipedal_leg_locomotion, task


@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("self_collision", (False, True))
def test_authored_floating_asset_spawns_and_clones_without_changing_source(tmp_path, fast, self_collision):
    source = Usd.Stage.CreateNew(str(tmp_path / "fixed_schaeffler.usda"))
    root = UsdGeom.Xform.Define(source, "/Robot").GetPrim()
    source.SetDefaultPrim(root)
    base = UsdGeom.Xform.Define(source, "/Robot/base_link").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    UsdPhysics.MassAPI.Apply(base).CreateMassAttr(1.0)
    joint = UsdPhysics.FixedJoint.Define(source, "/Robot/root_joint")
    joint.CreateBody1Rel().SetTargets([base.GetPath()])
    UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
    PhysxSchema.PhysxArticulationAPI.Apply(joint.GetPrim()).CreateSleepThresholdAttr(0.125)
    physical_names = ["base_link"] + [
        f"{side}_{name}"
        for side in ("right", "left")
        for name in (
            "hip_roll_link",
            "hip_yaw_link",
            "hip_pitch_rod_ad_link",
            "hip_pitch_rod_cd_link",
            "knee_cd_link",
            "ankle_6_link",
            "ankle_3_link",
        )
    ]
    display_names = schaeffler_locomotion._DISPLAY_COLLISION_BODY_NAMES
    assert len(set(display_names)) == 24 and set(display_names).isdisjoint(physical_names)
    for name in [*physical_names, *display_names]:
        body = UsdGeom.Xform.Define(source, f"/Robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        collider = UsdGeom.Cube.Define(source, f"/Robot/{name}/collision").GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider).CreateCollisionEnabledAttr(True)
    # An authored shape-level exclusion must survive the additional body-pair filters.
    existing_filter = UsdPhysics.FilteredPairsAPI.Apply(source.GetPrimAtPath(f"/Robot/{display_names[0]}"))
    existing_filter.CreateFilteredPairsRel().AddTarget("/Robot/base_link/collision")
    source.GetRootLayer().Save()
    original = source.GetRootLayer().ExportToString()

    floating = Usd.Stage.CreateNew(str(tmp_path / "floating_schaeffler.usda"))
    floating_root = UsdGeom.Xform.Define(floating, "/Robot").GetPrim()
    floating.SetDefaultPrim(floating_root)
    floating_root.GetReferences().AddReference(source.GetRootLayer().identifier)
    floating_base = floating.GetPrimAtPath("/Robot/base_link")
    floating_joint = floating.GetPrimAtPath("/Robot/root_joint")
    UsdPhysics.ArticulationRootAPI.Apply(floating_base)
    PhysxSchema.PhysxArticulationAPI.Apply(floating_base).CreateSleepThresholdAttr(0.125)
    floating_joint.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    floating_joint.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    UsdPhysics.FixedJoint(floating_joint).CreateJointEnabledAttr(False)
    floating.GetRootLayer().Save()
    floating_original = floating.GetRootLayer().ExportToString()

    cfg = SchaefflerBipedalLegFastFlatEnvCfg() if fast else SchaefflerBipedalLegFlatEnvCfg()
    spawn = cfg.scene.robot.spawn.replace(usd_path=floating.GetRootLayer().identifier)
    spawn.articulation_props.enabled_self_collisions = self_collision
    assert spawn.func is schaeffler_locomotion.spawn_schaeffler_bipedal_leg_locomotion
    stage = Usd.Stage.CreateInMemory()
    with sim_utils.use_stage(stage):
        for index in range(2):
            UsdGeom.Xform.Define(stage, f"/World/envs/env_{index}")
        spawn.func("/World/envs/env_.*/Robot", spawn)
        fixed_spawn = SCHAEFFLER_BIPEDAL_LEG_CFG.spawn.replace(usd_path=source.GetRootLayer().identifier)
        fixed_spawn.func("/World/FixedRobot", fixed_spawn)

    for index in range(2):
        base = stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot/base_link")
        joint = stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot/root_joint")
        assert base.HasAPI(UsdPhysics.ArticulationRootAPI)
        assert not joint.HasAPI(UsdPhysics.ArticulationRootAPI)
        assert not joint.HasAPI(PhysxSchema.PhysxArticulationAPI)
        assert not UsdPhysics.FixedJoint(joint).GetJointEnabledAttr().Get()
        articulation = PhysxSchema.PhysxArticulationAPI(base)
        assert articulation.GetSleepThresholdAttr().Get() == pytest.approx(0.125)
        assert (
            articulation.GetSolverPositionIterationCountAttr().Get()
            == spawn.articulation_props.solver_position_iteration_count
        )
        assert (
            articulation.GetSolverVelocityIterationCountAttr().Get()
            == spawn.articulation_props.solver_velocity_iteration_count
        )
        assert articulation.GetEnabledSelfCollisionsAttr().Get() is self_collision
        assert UsdPhysics.MassAPI(base).GetMassAttr().Get() == 1.0
        robot_path = f"/World/envs/env_{index}/Robot"
        body_paths = {f"{robot_path}/{name}" for name in [*physical_names, *display_names]}
        filtered_pairs = set()
        for name in display_names:
            body = stage.GetPrimAtPath(f"{robot_path}/{name}")
            targets = UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel().GetTargets()
            # Inherited/copied relationships must point into this clone, not env_0 or the ground.
            assert all(str(target).startswith(f"{robot_path}/") for target in targets)
            filtered_pairs.update(frozenset((str(body.GetPath()), str(target))) for target in targets)
        for name in display_names:
            path = f"{robot_path}/{name}"
            assert all(frozenset((path, other)) in filtered_pairs for other in body_paths - {path})
        physical_pairs = set()
        for name in physical_names:
            body = stage.GetPrimAtPath(f"{robot_path}/{name}")
            if body.HasAPI(UsdPhysics.FilteredPairsAPI):
                targets = UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel().GetTargets()
                assert all(str(target).startswith(f"{robot_path}/") for target in targets)
                physical_pairs.update(frozenset((str(body.GetPath()), str(target))) for target in targets)
        expected_physical_pairs = {
            frozenset((f"{robot_path}/{first}", f"{robot_path}/{second}"))
            for side in ("right", "left")
            for first, second in (
                ("base_link", f"{side}_hip_yaw_link"),
                (f"{side}_hip_yaw_link", f"{side}_hip_pitch_rod_cd_link"),
                (f"{side}_knee_cd_link", f"{side}_ankle_3_link"),
            )
        }
        # Only these six physical pairs: foot-foot, cross-leg, and terrain contact remain enabled.
        assert physical_pairs == expected_physical_pairs
        assert frozenset((f"{robot_path}/{display_names[0]}", f"{robot_path}/base_link/collision")) in filtered_pairs
        for name in [*physical_names, *display_names]:
            collider = UsdPhysics.CollisionAPI(stage.GetPrimAtPath(f"{robot_path}/{name}/collision"))
            assert collider.GetCollisionEnabledAttr().Get()

    fixed_joint = stage.GetPrimAtPath("/World/FixedRobot/root_joint")
    assert fixed_joint.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert UsdPhysics.FixedJoint(fixed_joint).GetJointEnabledAttr().Get()
    assert not stage.GetPrimAtPath("/World/FixedRobot/base_link").HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not source.GetRootLayer().dirty
    assert source.GetRootLayer().ExportToString() == original
    assert not floating.GetRootLayer().dirty
    assert floating.GetRootLayer().ExportToString() == floating_original


@pytest.mark.parametrize("missing", (False, True))
@pytest.mark.parametrize("body_name", ("right_hip_pitch_be1_link", "base_link", "left_ankle_3_link"))
def test_self_collision_filter_rejects_unrecognized_asset(missing, body_name):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    names = set(schaeffler_locomotion._DISPLAY_COLLISION_BODY_NAMES) | {
        name for pair in schaeffler_locomotion._INTERNAL_COLLISION_BODY_PAIRS for name in pair
    }
    for name in names - {body_name}:
        body = UsdGeom.Xform.Define(stage, f"/Robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
    if not missing:
        UsdGeom.Xform.Define(stage, f"/Robot/{body_name}")  # Exists, but is not a rigid body.
    with patch.object(sim_utils, "spawn_from_usd", return_value=root):
        with pytest.raises(ValueError, match=body_name):
            schaeffler_locomotion.spawn_schaeffler_bipedal_leg_locomotion.__wrapped__(
                "/Robot", SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.spawn
            )
    assert not any(body.HasAPI(UsdPhysics.FilteredPairsAPI) for body in Usd.PrimRange(root))


def test_amp_feature_contract_and_policy_separation():
    cfg, fast = SchaefflerBipedalLegAmpEnvCfg(), SchaefflerBipedalLegFastAmpEnvCfg()
    agent = SchaefflerBipedalLegAMPRunnerCfg()
    assert cfg.observations.to_dict() == fast.observations.to_dict()
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert cfg.observations.amp.frame.history_length == agent.algorithm.amp_cfg.history_length == 10
    params = cfg.observations.amp.frame.params
    assert params["asset_cfg"].joint_names == agent.algorithm.amp_cfg.joint_names
    assert params["asset_cfg"].body_names == agent.algorithm.amp_cfg.key_body_names == list(FOOT_BODY_NAMES)
    assert params["joint_position_scale"] == agent.algorithm.amp_cfg.joint_position_scale
    assert params["joint_velocity_scale"] == agent.algorithm.amp_cfg.joint_velocity_scale
    assert params["base_linear_velocity_scale"] == agent.algorithm.amp_cfg.base_linear_velocity_scale
    assert params["base_angular_velocity_scale"] == agent.algorithm.amp_cfg.base_angular_velocity_scale
    assert not cfg.observations.amp.enable_corruption
    assert agent.actor.distribution_cfg.class_name == "GaussianDistribution"


def test_actions_clip_measured_soft_limits_and_sync_each_apply():
    action = object.__new__(SchaefflerJointPositionAction)
    action.cfg = SchaefflerJointPositionActionCfg(
        asset_name="robot", joint_names=["a", "b"], transmission_names=("hip",)
    )
    action._env = SimpleNamespace()
    action._asset = SimpleNamespace(
        cfg=SimpleNamespace(auto_sync_display_joints=False),
        data=SimpleNamespace(soft_joint_pos_limits=torch.tensor([[[-0.3, 0.4], [-0.5, 0.7]]])),
        set_joint_position_target=Mock(),
    )
    action._joint_ids = [1, 0]
    action._scale, action._offset = 0.5, torch.tensor([[0.1, 0.2]])
    action._raw_actions = torch.zeros(1, 2)
    action.process_actions(torch.tensor([[100.0, -100.0]]))
    torch.testing.assert_close(action.processed_actions, torch.tensor([[0.7, -0.3]]))
    module = "isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.actions"
    with patch(f"{module}.sync_parallel_transmission_display_joints") as sync:
        for _ in range(3):
            action.apply_actions()
        assert sync.call_count == 3
        action._asset.cfg.auto_sync_display_joints = True
        action.apply_actions()
        assert sync.call_count == 3
        action._asset.cfg.auto_sync_display_joints = False
        action.cfg.transmission_names = ()
        action.apply_actions()
        assert sync.call_count == 3
    assert action._asset.set_joint_position_target.call_count == 5


def test_amp_frame_uses_absolute_positions_and_link_not_com_velocity():
    asset = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=torch.tensor([[1.0, 2.0, 999.0]]),
            joint_vel=torch.tensor([[4.0, 6.0, 999.0]]),
            root_link_lin_vel_b=torch.tensor([[3.0, 4.0, 5.0]]),
            root_link_ang_vel_b=torch.tensor([[0.1, 0.2, 0.3]]),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            root_link_pos_w=torch.tensor([[10.0, 20.0, 30.0]]),
            root_link_quat_w=torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]]),
            body_link_pos_w=torch.tensor([[[10.0, 21.0, 29.0], [11.0, 20.0, 29.0]]]),
            root_lin_vel_b=torch.tensor([[-100.0, -100.0, -100.0]]),
        )
    )
    env = SimpleNamespace(scene={"robot": asset})
    frame = amp_frame(env, SceneEntityCfg("robot", joint_ids=[1, 0], body_ids=[1, 0]), 9.0, 7.0, 0.05, 1.0)
    torch.testing.assert_close(
        frame,
        torch.tensor(
            [[18.0, 9.0, 0.3, 0.2, 21.0, 28.0, 35.0, 0.1, 0.2, 0.3, 0.0, 0.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, -1.0]]
        ),
    )


def test_terminal_capture_precedes_reset_and_ignores_recorder_interim_obs():
    env = object.__new__(BipedalLegEnv)
    env._is_closed = True  # This test does not own a simulator instance.
    env._amp_history_length, env._amp_frame_dim = 3, 13
    env._amp_terminal_buffer = torch.zeros(2, 39)
    previous = torch.arange(78.0).reshape(2, 39)
    env.obs_buf, env.extras = {"amp": previous}, {}
    env._capture_amp_terminals = False
    env.scene = {
        "robot": SimpleNamespace(
            data=SimpleNamespace(
                joint_pos=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                joint_vel=torch.ones(2, 2),
                root_link_lin_vel_b=torch.ones(2, 3),
                root_link_ang_vel_b=torch.ones(2, 3),
                projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(2, -1),
                root_link_pos_w=torch.zeros(2, 3),
                root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, -1),
                body_link_pos_w=torch.zeros(2, 1, 3),
            )
        )
    }
    env._amp_frame_params = dict(
        asset_cfg=SceneEntityCfg("robot", joint_ids=[0, 1], body_ids=[]),
        joint_position_scale=9.0,
        base_linear_velocity_scale=7.0,
        joint_velocity_scale=0.05,
        base_angular_velocity_scale=1.0,
    )
    expected_frame = amp_frame(env, **env._amp_frame_params)[1]

    def parent_step(action):
        # A recorder can replace obs_buf before ManagerBasedRLEnv calls _reset_idx.
        env.obs_buf = {"amp": torch.full((2, 39), -999.0)}
        env._reset_idx(torch.tensor([1]))
        return "stepped"

    def parent_reset(ids):
        env.scene["robot"].data.joint_pos[ids] = 0.0

    with patch.object(ManagerBasedRLEnv, "step", side_effect=parent_step):
        with patch.object(ManagerBasedRLEnv, "_reset_idx", side_effect=parent_reset) as reset:
            assert env.step(torch.zeros(2, 2)) == "stepped"
            reset.assert_called_once()
    assert not env._capture_amp_terminals
    actual = env.extras["amp_terminal_observations"]
    torch.testing.assert_close(actual[0], torch.zeros(39))
    torch.testing.assert_close(actual[1, :26], previous[1, 13:])
    torch.testing.assert_close(actual[1, 26:], expected_frame)


def test_native_observation_history_matches_oldest_first_reset_padding():
    env = SimpleNamespace(num_envs=2, device="cpu", sim=SimpleNamespace(is_playing=lambda: True))
    env.frame = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    group = ObservationGroupCfg()
    group.frame = ObservationTermCfg(func=lambda env: env.frame.clone(), history_length=3)
    manager = ObservationManager({"amp": group}, env)
    first = manager.compute(update_history=True)["amp"].reshape(2, 3, 2)
    torch.testing.assert_close(first[:, 0], env.frame)
    torch.testing.assert_close(first[:, 2], env.frame)
    env.frame += 10.0
    manager.reset(torch.tensor([1]))
    following = manager.compute(update_history=True)["amp"].reshape(2, 3, 2)
    torch.testing.assert_close(following[0, :2], first[0, :2])
    torch.testing.assert_close(following[0, 2], env.frame[0])
    torch.testing.assert_close(following[1], env.frame[1].expand(3, 2))
