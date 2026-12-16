# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Whole-body task/action/reset checks using numerical actuators, without the external USD."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

from dataclasses import fields
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from isaaclab.managers import EventTermCfg, ObservationTermCfg
from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
)
from isaaclab_parallel_transmission.robots import (
    SCHAEFFLER_BIPEDAL_LEG_CFG,
    SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES,
    SCHAEFFLER_BIPEDAL_LEG_FAST_CFG,
    SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.config.schaeffler_bipedal_leg import (
    fast_joint_pos_env_cfg,
    joint_pos_env_cfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.mdp.actions import (
    BipedalLegSe3JointPositionAction,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.mdp.events import (
    reset_bipedal_leg_displays,
)
from isaaclab_parallel_transmission.teleop import Se3DualArmKeyboardCfg

_OUTPUTS = SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
_DISPLAYS = SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES
_TRANSMISSIONS = tuple(f"{side}_{name}" for side in ("right", "left") for name in ("hip_pitch", "knee_pitch", "ankle"))
_TRANSMISSION_TYPES = (
    LinearFourBarRevoluteActuatorCfg,
    DualLinearPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
)


@pytest.mark.parametrize(
    "suffix, cls",
    [
        ("", joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg),
        ("-Play", joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg_PLAY),
        ("-Fast", fast_joint_pos_env_cfg.SchaefflerBipedalLegFastEnvCfg),
        ("-Fast-Play", fast_joint_pos_env_cfg.SchaefflerBipedalLegFastEnvCfg_PLAY),
    ],
)
def test_registered_config_and_twelve_output_coverage(suffix, cls):
    spec = gym.spec(f"Isaac-Bipedal-Leg-Schaeffler{suffix}-v0")
    module = "fast_joint_pos_env_cfg" if "Fast" in suffix else "joint_pos_env_cfg"
    assert spec.kwargs["env_cfg_entry_point"].endswith(f".{module}:{cls.__name__}")
    cfg = cls()
    cfg.validate()
    assert cfg.output_joint_names == _OUTPUTS
    assert len(_OUTPUTS) == len(set(_OUTPUTS)) == 12
    assert len(_DISPLAYS) == len(set(_DISPLAYS)) == 32
    assert set(_OUTPUTS).isdisjoint(_DISPLAYS)
    assert cfg.scene.robot.prim_path == "{ENV_REGEX_NS}/Robot"
    assert cfg.scene.num_envs == (1 if suffix.endswith("-Play") else 16)
    assert cfg.sim.dt == 1.0 / 960.0
    assert cfg.sim.dt * cfg.decimation == pytest.approx(1.0 / 60.0)
    assert list(vars(cfg.actions)) == ["right_leg", "left_leg"]
    for side, outputs in (("right", _OUTPUTS[:6]), ("left", _OUTPUTS[6:])):
        action = getattr(cfg.actions, f"{side}_leg")
        assert action.joint_names == outputs
        assert action.actuator_prefix == f"{side}_"
        assert action.input_action_indices == (2, 5, 0, 1, 4, 3)
    keyboard = cfg.teleop_devices.devices["keyboard"]
    assert isinstance(keyboard, Se3DualArmKeyboardCfg)
    assert not keyboard.gripper_term and not keyboard.left_arm_first
    assert keyboard.switch_arm_key == "B" and keyboard.reset_key == "R"
    groups = cfg.scene.robot.actuators
    assert set(groups) == {*_TRANSMISSIONS, "hip_roll_yaw", "display_joints"}
    owned = [joint for group in groups.values() for joint in group.joint_names_expr]
    assert len(owned) == len(set(owned)) == 44
    assert set(owned) == set(_OUTPUTS + _DISPLAYS)


def test_observations_and_events_cover_both_sides_without_shared_state():
    first = joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg()
    second = joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg()
    for term in (first.observations.policy.output_joint_pos, first.observations.policy.output_joint_vel):
        assert term.params["asset_cfg"].joint_names == _OUTPUTS
        assert term.params["asset_cfg"].preserve_order
    seen = set()
    for side in ("right", "left"):
        group = getattr(first.observations, f"{side}_transmission")
        assert not group.concatenate_terms and not group.enable_corruption
        for term in vars(group).values():
            if isinstance(term, ObservationTermCfg):
                name = term.params["actuator_name"]
                assert name.startswith(f"{side}_")
                seen.add(name)
    assert seen == set(_TRANSMISSIONS)
    sync = [term for term in vars(first.events).values() if isinstance(term, EventTermCfg) and term.mode == "interval"]
    assert [term.params["actuator_name"] for term in sync] == list(_TRANSMISSIONS)
    assert all(term.interval_range_s == (1.0 / 60.0,) * 2 for term in sync)
    assert first.events.reset_scene.params["reset_joint_targets"]
    assert first.events.reset_displays.params["actuator_names"] == _TRANSMISSIONS
    first.observations.right_transmission.hip_length.params["actuator_name"] = "changed"
    first.actions.right_leg.joint_names[0] = "changed"
    first.scene.robot.actuators["right_hip_pitch"].actuator_mount[0] = 99.0
    assert first.observations.left_transmission.hip_length.params["actuator_name"] == "left_hip_pitch"
    assert second.observations.right_transmission.hip_length.params["actuator_name"] == "right_hip_pitch"
    assert second.actions.right_leg.joint_names == _OUTPUTS[:6]
    assert second.scene.robot.actuators["right_hip_pitch"].actuator_mount[0] != 99.0
    assert SCHAEFFLER_BIPEDAL_LEG_CFG.actuators["right_hip_pitch"].actuator_mount[0] != 99.0


def test_fast_task_has_only_policy_and_reset_without_mutating_full_profile():
    cfg = fast_joint_pos_env_cfg.SchaefflerBipedalLegFastEnvCfg()
    other = fast_joint_pos_env_cfg.SchaefflerBipedalLegFastEnvCfg()
    assert set(vars(cfg.observations)) == {"policy"}
    assert set(vars(cfg.events)) == {"reset_scene"}
    assert cfg.events.reset_scene.params["reset_joint_targets"]
    for term in (cfg.observations.policy.output_joint_pos, cfg.observations.policy.output_joint_vel):
        assert term.params["asset_cfg"].joint_names == _OUTPUTS
        assert term.params["asset_cfg"].preserve_order
    for name in _TRANSMISSIONS:
        full = SCHAEFFLER_BIPEDAL_LEG_CFG.actuators[name]
        fast = cfg.scene.robot.actuators[name]
        expected_type = (
            FastDualLinearPitchRollActuatorCfg if name.endswith("ankle") else FastLinearFourBarRevoluteActuatorCfg
        )
        assert type(fast) is expected_type
        for field in fields(fast):
            if field.name != "class_type":
                assert getattr(fast, field.name) == getattr(full, field.name)
        if name.endswith("ankle"):
            assert not hasattr(full, "inverse_damping")
            assert not hasattr(fast, "inverse_damping")
        else:
            assert full.inverse_damping == fast.inverse_damping == 1.0e-4
        assert not hasattr(fast, "display_joint_targets")
        assert not hasattr(fast, "transmission_root_link")
        assert fast.joint_names_expr is not full.joint_names_expr
    for name in ("hip_roll_yaw", "display_joints"):
        assert cfg.scene.robot.actuators[name].to_dict() == SCHAEFFLER_BIPEDAL_LEG_CFG.actuators[name].to_dict()
    cfg.scene.robot.actuators["right_hip_pitch"].actuator_mount[0] = 99.0
    cfg.scene.robot.actuators["left_ankle"].base_anchors[0][0] = 99.0
    for robot_cfg in (other.scene.robot, SCHAEFFLER_BIPEDAL_LEG_FAST_CFG, SCHAEFFLER_BIPEDAL_LEG_CFG):
        assert robot_cfg.actuators["right_hip_pitch"].actuator_mount[0] != 99.0
        assert robot_cfg.actuators["left_ankle"].base_anchors[0][0] != 99.0
    assert len(vars(joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg().events)) == 8


@pytest.mark.parametrize("name", _TRANSMISSIONS)
@pytest.mark.parametrize("reverse_order", [False, True])
def test_fast_efforts_match_full_with_schaeffler_geometry_at_five_hz_and_saturation(name, reverse_order):
    phase = torch.linspace(0.0, 2.0 * torch.pi, 193).unsqueeze(-1)
    if name.endswith("ankle"):
        q = torch.cat((0.5 * phase.sin(), 0.25 * phase.cos()), dim=-1)
        qd = 10.0 * torch.pi * torch.cat((0.5 * phase.cos(), -0.25 * phase.sin()), dim=-1)
    else:
        center, amplitude = (0.5, 0.34) if name.endswith("knee_pitch") else (0.0, 0.22)
        q = center + amplitude * phase.sin()
        qd = 10.0 * torch.pi * amplitude * phase.cos()
    names = list(SCHAEFFLER_BIPEDAL_LEG_CFG.actuators[name].joint_names_expr)
    if reverse_order:
        names.reverse()
        q, qd = q.flip(-1), qd.flip(-1)
    models = []
    for robot_cfg in (SCHAEFFLER_BIPEDAL_LEG_CFG, SCHAEFFLER_BIPEDAL_LEG_FAST_CFG):
        cfg = robot_cfg.actuators[name].copy()
        models.append(cfg.class_type(cfg, joint_names=names, joint_ids=slice(None), num_envs=len(q), device="cpu"))
    full, fast = models
    torch.testing.assert_close(fast.joint_position_limit_overrides_sim, full.joint_position_limit_overrides_sim)
    for actuator in models:
        position, velocity = actuator.compute_control_state(q, qd)
        torch.testing.assert_close(position, q)
        torch.testing.assert_close(velocity, qd)
    # Normal output PD, missing targets, then out-of-range targets and saturated feedforward.
    for position, velocity, effort in (
        (q + 0.08 * phase.cos(), torch.zeros_like(q), torch.zeros_like(q)),
        (None, None, None),
        (q + 6.0 * phase.cos(), qd, 500.0 * phase.sin().expand_as(q)),
    ):
        for actuator in models:
            command = ArticulationActions(joint_positions=position, joint_velocities=velocity, joint_efforts=effort)
            result = actuator.compute(command, q, qd)
            assert result.joint_positions is None and result.joint_velocities is None
            assert torch.isfinite(result.joint_efforts).all()
            assert (result.joint_efforts.abs() <= actuator.effort_limit + 1.0e-5).all()
        torch.testing.assert_close(fast.computed_effort, full.computed_effort, atol=3.0e-4, rtol=2.0e-5)
        torch.testing.assert_close(fast.applied_effort, full.applied_effort, atol=3.0e-4, rtol=2.0e-5)
    assert not hasattr(fast, "display_joint_positions")
    assert not hasattr(fast, "actuator_positions")


@pytest.fixture(params=[False, True], ids=["full", "fast"])
def action_pair(request):
    cfg = (
        fast_joint_pos_env_cfg.SchaefflerBipedalLegFastEnvCfg()
        if request.param
        else joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg()
    )
    robot = _Robot(cfg.scene.robot)
    env = SimpleNamespace(num_envs=2, device="cpu", scene={"robot": robot}, common_step_counter=1, _sim_step_counter=2)
    actions = [BipedalLegSe3JointPositionAction(getattr(cfg.actions, f"{side}_leg"), env) for side in ("right", "left")]
    return env, actions


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("channel, output", [(0, 2), (1, 3), (2, 0), (3, 5), (4, 4), (5, 1)])
def test_all_twelve_channels_hold_the_inactive_leg_and_target_only_outputs(action_pair, side, channel, output):
    env, actions = action_pair
    command = torch.zeros(2, 12)
    command[:, 6 * side + channel] = 0.05 if channel < 3 else 0.02
    for index, action in enumerate(actions):
        assert action.action_dim == 6
        action.process_actions(command[:, 6 * index : 6 * (index + 1)])
        action.process_actions(torch.zeros(2, 6))
        action.apply_actions()
    expected = torch.zeros(2, 12)
    expected[:, 6 * side + output] = 0.005
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(_OUTPUTS, preserve_order=True)
    torch.testing.assert_close(robot.position_targets[:, ids], expected)
    ids, _ = robot.find_joints(_DISPLAYS, preserve_order=True)
    torch.testing.assert_close(robot.position_targets[:, ids], torch.zeros(2, 32))


def test_both_actions_accumulate_clip_without_windup_and_reset_selected_environments(action_pair):
    env, actions = action_pair
    robot = env.scene["robot"]
    for action in actions:
        ids, _ = robot.find_joints(action.cfg.joint_names, preserve_order=True)
        limits = robot.data.joint_pos_limits[:, ids]
        action.process_actions(torch.full((2, 6), 100.0))
        action.process_actions(torch.full((2, 6), 100.0))
        torch.testing.assert_close(action.processed_actions, limits[..., 1])
        action.process_actions(torch.full((2, 6), -0.01))
        torch.testing.assert_close(action.processed_actions, limits[..., 1] - 0.01 * torch.tensor(action.cfg.scale))
        action.process_actions(torch.full((2, 6), -100.0))
        torch.testing.assert_close(action.processed_actions, limits[..., 0])
        before = action.processed_actions[0].clone()
        measured = torch.arange(6) * 0.01
        robot.data.joint_pos[1, ids] = measured
        action.reset(torch.tensor([1]))
        torch.testing.assert_close(action.processed_actions[0], before)
        torch.testing.assert_close(action.processed_actions[1], measured)
        torch.testing.assert_close(action.raw_actions[1], torch.zeros(6))


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_action_indices": (0, 1, 2, 3, 4, 4)},
        {"input_action_indices": (0, 1, 2, 3, 4, 6)},
        {"scale": (0.1,) * 4},
        {"scale": (0.1,) * 5 + (float("nan"),)},
        {"actuator_prefix": "left_"},
    ],
)
def test_six_joint_action_rejects_invalid_channels_or_wrong_side(action_pair, overrides):
    env, actions = action_pair
    with pytest.raises(ValueError):
        BipedalLegSe3JointPositionAction(actions[0].cfg.replace(**overrides), env)


@pytest.mark.parametrize("env_ids", [None, torch.tensor([1])])
@pytest.mark.parametrize("action_pair", [False], indirect=True)
def test_six_transmission_reset_invalidates_same_tick_cache_and_telemetry_is_finite(action_pair, env_ids):
    env, _ = action_pair
    robot = env.scene["robot"]
    reset_bipedal_leg_displays(env, None, actuator_names=_TRANSMISSIONS)
    before = robot.data.joint_pos[0].clone()
    ids, _ = robot.find_joints(_OUTPUTS, preserve_order=True)
    robot.data.joint_pos[1, ids] = torch.tensor([0.05, -0.05, 0.1, 0.2, 0.1, -0.1] * 2)
    reset_bipedal_leg_displays(env, env_ids, actuator_names=_TRANSMISSIONS)
    for name in _TRANSMISSIONS:
        actuator = robot.actuators[name]
        assert actuator.display_joint_ik_valid.all()
        display_ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
        torch.testing.assert_close(robot.data.joint_pos[1, display_ids], actuator.display_joint_positions[1])
        torch.testing.assert_close(robot.position_targets[1, display_ids], actuator.display_joint_positions[1])
        assert actuator.display_joint_positions[1].abs().max() > 1.0e-4
    if env_ids is not None:
        torch.testing.assert_close(robot.data.joint_pos[0], before)
    cfg = joint_pos_env_cfg.SchaefflerBipedalLegEnvCfg()
    for side in ("right", "left"):
        for term in vars(getattr(cfg.observations, f"{side}_transmission")).values():
            if isinstance(term, ObservationTermCfg):
                assert torch.isfinite(term.func(env, **term.params)).all()


class _Robot:
    """Scrambled simulator joint order with real numeric transmission models and recorded target writes."""

    def __init__(self, robot_cfg):
        self.joint_names = list(reversed(_OUTPUTS + _DISPLAYS))
        q = torch.zeros(2, len(self.joint_names))
        limits = torch.tensor([-0.5, 0.5]).repeat(2, len(self.joint_names), 1)
        limits[1] *= 0.5
        self.data = SimpleNamespace(
            joint_pos=q, joint_vel=torch.zeros_like(q), joint_pos_limits=limits, _sim_timestamp=1.0
        )
        self.position_targets = torch.zeros_like(q)
        self.velocity_targets = torch.zeros_like(q)
        self.actuators = {}
        for name, cfg in robot_cfg.copy().actuators.items():
            names = cfg.joint_names_expr
            ids, _ = self.find_joints(names, preserve_order=True)
            if isinstance(cfg, _TRANSMISSION_TYPES):
                self.actuators[name] = cfg.class_type(
                    cfg, joint_names=names, joint_ids=torch.tensor(ids), num_envs=2, device="cpu"
                )
            else:
                self.actuators[name] = SimpleNamespace(cfg=cfg, joint_names=list(names))

    def find_joints(self, names, preserve_order=False):
        assert preserve_order
        ids = [self.joint_names.index(name) for name in names if name in self.joint_names]
        return ids, [self.joint_names[index] for index in ids]

    @staticmethod
    def _write(buffer, value, joint_ids, env_ids=None):
        rows = torch.arange(buffer.shape[0])
        if env_ids is not None:
            rows = rows[env_ids]
        buffer[rows[:, None], torch.as_tensor(joint_ids)] = value

    def set_joint_position_target(self, value, joint_ids, env_ids=None):
        self._write(self.position_targets, value, joint_ids, env_ids)

    def set_joint_velocity_target(self, value, joint_ids, env_ids=None):
        self._write(self.velocity_targets, value, joint_ids, env_ids)

    def write_joint_state_to_sim(self, position, velocity, joint_ids, env_ids=None):
        self._write(self.data.joint_pos, position, joint_ids, env_ids)
        self._write(self.data.joint_vel, velocity, joint_ids, env_ids)
