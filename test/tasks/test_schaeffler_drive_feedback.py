# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402
from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.types import ArticulationActions

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg import mdp
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.constants import (
    DEFAULT_MOTION_FILE,
    TRANSMISSION_NAMES,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.motion import SchaefflerMotion


@pytest.mark.parametrize("suffix", ("", "-Fast", "-AMP", "-AMP-Fast"))
@pytest.mark.parametrize("play", (False, True))
def test_drive_feedback_registrations_preserve_actor_and_privileged_contracts(suffix, play):
    tail = suffix + ("-Play" if play else "") + "-v0"
    task = "Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg"
    original = load_cfg_from_registry(task + tail, "env_cfg_entry_point")
    cfg = load_cfg_from_registry(task + "-Drive-Feedback" + tail, "env_cfg_entry_point")
    assert cfg.observations.policy.joint_pos.func is mdp.drive_feedback_joint_pos_rel
    assert cfg.observations.policy.joint_vel.func is mdp.drive_feedback_joint_vel_rel
    policy = cfg.observations.policy.to_dict()
    for name in ("joint_pos", "joint_vel"):
        policy[name]["func"] = original.observations.policy.to_dict()[name]["func"]
        assert policy[name]["params"].pop("transmission_names") == TRANSMISSION_NAMES
    assert policy == original.observations.policy.to_dict()
    assert cfg.observations.critic.to_dict() == original.observations.critic.to_dict()
    if "AMP" in suffix:
        assert cfg.observations.amp.to_dict() == original.observations.amp.to_dict()
    assert cfg.actions.to_dict() == original.actions.to_dict()
    assert cfg.rewards.to_dict() == original.rewards.to_dict()
    assert cfg.events.to_dict() == original.events.to_dict()
    for name in TRANSMISSION_NAMES:
        assert cfg.scene.robot.actuators[name].feedback_mode == "drive_state"
        assert original.scene.robot.actuators[name].feedback_mode == "joint_state"


@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("name", TRANSMISSION_NAMES)
def test_schaeffler_working_box_reconstruction_and_controller_parity(fast, name):
    feedback_robot = (
        SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG
        if fast
        else SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG
    )
    original_robot = SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG if fast else SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG
    cfg = feedback_robot.actuators[name]
    original_cfg = original_robot.actuators[name]
    if name.endswith("ankle"):
        original_cfg = original_cfg.replace(pitch_limit=cfg.pitch_limit, roll_limit=cfg.roll_limit)
    count = len(cfg.joint_names_expr)
    kwargs = dict(joint_names=cfg.joint_names_expr, joint_ids=list(range(count)), num_envs=257, device="cpu")
    sensed, original = cfg.class_type(cfg, **kwargs), original_cfg.class_type(original_cfg, **kwargs)
    limits = sensed._drive_feedback.limits
    generator = torch.Generator().manual_seed(42)
    q_model = limits[:, 0] + torch.rand(257, count, generator=generator) * (limits[:, 1] - limits[:, 0])
    q = sensed._from_model_effort(q_model - sensed._joint_position_offset)
    qd = torch.randn(257, count, generator=generator) * 2.0
    # Each sample starts at the configured home, not the true pose.
    state = sensed.refresh_drive_feedback(q, qd)
    q_est, qd_est = sensed.get_estimated_joint_state()
    torch.testing.assert_close(q_est, q, atol=8.0e-5, rtol=1.0e-3)
    torch.testing.assert_close(qd_est, qd, atol=1.0e-3, rtol=1.0e-3)
    assert state.valid.all()
    target = q + 0.01
    action = ArticulationActions(target, qd * 0.9)
    expected = original.compute(dataclasses.replace(action), q, qd).joint_efforts.clone()
    actual = sensed.compute(dataclasses.replace(action), q, qd).joint_efforts
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.01)
    assert original_cfg.feedback_mode == "joint_state"
    if name.endswith("ankle"):
        assert original_robot.actuators[name].pitch_limit != cfg.pitch_limit
        assert cfg.pitch_limit == [-0.8, 0.4]


@pytest.mark.parametrize("fast", (False, True))
def test_reference_clip_fits_operating_limits_and_reconstructs_from_home(fast):
    robot = (
        SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG
        if fast
        else SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG
    )
    for name in TRANSMISSION_NAMES:
        cfg = robot.actuators[name]
        motion = SchaefflerMotion(DEFAULT_MOTION_FILE, cfg.joint_names_expr)
        q, qd = torch.from_numpy(motion.joint_pos), torch.from_numpy(motion.joint_vel)
        actuator = cfg.class_type(
            cfg,
            joint_names=cfg.joint_names_expr,
            joint_ids=list(range(q.shape[1])),
            num_envs=motion.num_frames,
            device="cpu",
        )
        limits = torch.tensor([cfg.pitch_limit, cfg.roll_limit] if q.shape[1] == 2 else [cfg.output_joint_limit])
        q_model = actuator._to_model_position(q)
        assert ((q_model >= limits[:, 0]) & (q_model <= limits[:, 1])).all(), name
        actuator.refresh_drive_feedback(q, qd)
        estimated_q, estimated_qd = actuator.get_estimated_joint_state()
        torch.testing.assert_close(estimated_q, q, atol=8.0e-5, rtol=1.0e-3)
        torch.testing.assert_close(estimated_qd, qd, atol=1.0e-3, rtol=1.0e-3)


def test_fresh_policy_feedback_after_physics_and_partial_reset_without_overwriting_truth():
    cfg = SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG.actuators["right_knee_pitch"]
    actuator = cfg.class_type(cfg, joint_names=cfg.joint_names_expr, joint_ids=[1], num_envs=2, device="cpu")
    data = SimpleNamespace(
        joint_pos=torch.tensor([[0.1, 0.5, float("nan")], [0.2, 0.6, float("nan")]]),
        joint_vel=torch.tensor([[0.3, 0.2, float("nan")], [0.4, 0.3, float("nan")]]),
        default_joint_pos=torch.tensor([[0.05, 0.4, 0.0]]).expand(2, -1),
        default_joint_vel=torch.zeros(2, 3),
        _sim_timestamp=0.0,
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data, actuators={"knee": actuator})})
    selection = SceneEntityCfg("robot", joint_ids=[1, 0])  # Display NaNs must never enter policy observations.
    params = dict(asset_cfg=selection, transmission_names=("knee",))
    encode = actuator._drive_feedback.encode

    def biased_encoder(position, velocity):
        return encode(position + 0.0001, velocity)

    with patch.object(actuator._drive_feedback, "encode", side_effect=biased_encoder):
        with patch.object(actuator, "refresh_drive_feedback", wraps=actuator.refresh_drive_feedback) as refresh:
            for stage in range(3):
                truth = data.joint_pos.clone()
                position = mdp.drive_feedback_joint_pos_rel(env, **params)
                velocity = mdp.drive_feedback_joint_vel_rel(env, **params)
                assert refresh.call_count == stage + 1  # Position and velocity share one fresh sample.
                torch.testing.assert_close(data.joint_pos, truth, equal_nan=True)
                assert torch.isfinite(position).all() and torch.isfinite(velocity).all()
                estimated, estimated_velocity = actuator.get_estimated_joint_state()
                torch.testing.assert_close(position[:, 0], estimated[:, 0] - data.default_joint_pos[:, 1])
                torch.testing.assert_close(velocity[:, 0], estimated_velocity[:, 0])
                torch.testing.assert_close(position[:, 1], data.joint_pos[:, 0] - data.default_joint_pos[:, 0])
                assert not torch.allclose(position[:, 0], mdp.joint_pos_rel(env, selection)[:, 0])
                if stage == 0:
                    data.joint_pos[:, 1] += 0.01
                    data._sim_timestamp += 0.001
                elif stage == 1:
                    actuator.reset([0])
                    data.joint_pos[0, 1] = 0.45  # Reset without advancing the physics timestamp.


def test_drive_feedback_observations_reject_a_misconfigured_transmission():
    cfg = SCHAEFFLER_BIPEDAL_LEG_FAST_LOCOMOTION_CFG.actuators["right_knee_pitch"]
    env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators={"knee": SimpleNamespace(cfg=cfg)})})
    with pytest.raises(ValueError, match="all named transmissions"):
        mdp.drive_feedback_joint_pos_rel(env, SceneEntityCfg("robot"), ("knee",))
