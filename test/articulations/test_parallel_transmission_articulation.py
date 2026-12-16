# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the parallel-transmission articulation specialization."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

from types import SimpleNamespace

import pytest
import torch

from isaaclab.assets import Articulation
from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.articulations.parallel_transmission_articulation import (
    ParallelTransmissionArticulation,
)


def test_parallel_actuator_hooks_are_articulation_specialization():
    assert issubclass(ParallelTransmissionArticulation, Articulation)
    assert not hasattr(Articulation, "_apply_parallel_actuator_position_limit_overrides")
    assert not hasattr(Articulation, "_apply_actuator_model_to_group")
    assert "_apply_actuator_model_to_group" in ParallelTransmissionArticulation.__dict__


def test_transmission_display_targets_use_current_force_state_before_display_drive_compute():
    class _FakeArticulation:
        _apply_actuator_model_to_group = ParallelTransmissionArticulation._apply_actuator_model_to_group
        set_joint_position_target = Articulation.set_joint_position_target
        set_joint_velocity_target = Articulation.set_joint_velocity_target

    asset = _FakeArticulation()
    asset._data = SimpleNamespace(
        joint_pos=torch.tensor([[0.0, 0.2, 0.1], [0.0, -0.3, 0.1]]),
        joint_vel=torch.tensor([[0.0, 0.4, 0.0], [0.0, -0.5, 0.0]]),
        joint_pos_target=torch.zeros(2, 3),
        joint_vel_target=torch.zeros(2, 3),
        joint_effort_target=torch.zeros(2, 3),
        computed_torque=torch.zeros(2, 3),
        applied_torque=torch.zeros(2, 3),
        soft_joint_vel_limits=torch.zeros(2, 3),
    )
    asset._joint_pos_target_sim = torch.zeros(2, 3)
    asset._joint_vel_target_sim = torch.zeros(2, 3)
    asset._joint_effort_target_sim = torch.zeros(2, 3)
    asset._transmission_display_joint_ids = {"transmission": [0]}
    order = []
    state = {}

    def actuator(index):
        return SimpleNamespace(
            joint_indices=[index],
            computed_effort=torch.zeros(2, 1),
            applied_effort=torch.zeros(2, 1),
            velocity_limit=torch.ones(2, 1),
        )

    transmission, display, ordinary = actuator(1), actuator(0), actuator(2)

    def compute_transmission(action, joint_pos, joint_vel):
        order.append("transmission")
        state["position"], state["velocity"] = 2.0 * joint_pos, 2.0 * joint_vel
        transmission.computed_effort = transmission.applied_effort = -joint_pos
        return ArticulationActions(joint_efforts=transmission.applied_effort)

    def compute_display(action, joint_pos, joint_vel):
        order.append("display")
        torch.testing.assert_close(action.joint_positions, 2.0 * asset._data.joint_pos[:, [1]])
        torch.testing.assert_close(action.joint_velocities, 2.0 * asset._data.joint_vel[:, [1]])
        display.computed_effort = display.applied_effort = (
            10.0 * (action.joint_positions - joint_pos) + action.joint_velocities - joint_vel
        )
        return action

    def compute_ordinary(action, joint_pos, joint_vel):
        order.append("ordinary")
        return action

    transmission.compute = compute_transmission
    transmission.get_display_joint_state = lambda: (["slider"], state["position"], state["velocity"])
    display.compute, ordinary.compute = compute_display, compute_ordinary
    # Deliberately put the receiving display drive before its transmission in config order.
    asset.actuators = {"display": display, "ordinary": ordinary, "transmission": transmission}
    for _ in range(2):
        ParallelTransmissionArticulation._apply_actuator_model(asset)
        torch.testing.assert_close(asset._joint_pos_target_sim[:, [0]], state["position"])
        torch.testing.assert_close(asset._joint_vel_target_sim[:, [0]], state["velocity"])
        torch.testing.assert_close(asset._data.applied_torque[:, [0]], display.applied_effort)
        # A partial reset can write new state without advancing a simulation clock.
        asset._data.joint_pos[1, 1] = 0.7
        asset._data.joint_vel[1, 1] = -0.1
    assert order == ["transmission", "display", "ordinary"] * 2


def test_parallel_actuator_position_limit_overrides_merge_finite_endpoints():
    class _FakeArticulation:
        device = "cpu"
        num_joints = 3

        def __init__(self):
            self._data = SimpleNamespace(joint_pos_limits=torch.tensor([[[-1.0, 1.0], [-2.0, 2.0], [-3.0, 3.0]]]))
            self.written_limits = None
            self.written_joint_ids = None

        def write_joint_position_limit_to_sim(self, limits, joint_ids):
            self.written_limits = limits
            self.written_joint_ids = joint_ids

    articulation = _FakeArticulation()
    actuator = SimpleNamespace(
        joint_position_limit_overrides_sim=torch.tensor([[-float("inf"), 0.4], [-0.3, float("inf")]]),
        num_joints=2,
        joint_indices=torch.tensor([2, 0]),
        joint_names=["joint_2", "joint_0"],
    )

    ParallelTransmissionArticulation._apply_parallel_actuator_position_limit_overrides(articulation, "test", actuator)

    torch.testing.assert_close(
        articulation.written_limits,
        torch.tensor([[[-3.0, 0.4], [-0.3, 1.0]]]),
    )
    torch.testing.assert_close(articulation.written_joint_ids, torch.tensor([2, 0]))


def test_parallel_actuator_named_position_limit_overrides_resolve_physx_joints_by_name():
    class _FakeArticulation:
        device = "cpu"
        num_joints = 3
        joint_names = ["wrist_roll", "other", "wrist_pitch"]

        def __init__(self):
            self._data = SimpleNamespace(joint_pos_limits=torch.tensor([[[-1.0, 1.0], [-2.0, 2.0], [-3.0, 3.0]]]))
            self.written_limits = None
            self.written_joint_ids = None

        def write_joint_position_limit_to_sim(self, limits, joint_ids):
            self.written_limits = limits
            self.written_joint_ids = joint_ids

    articulation = _FakeArticulation()
    actuator = SimpleNamespace(
        joint_position_limit_overrides_sim=torch.tensor([[9.0, 10.0], [11.0, 12.0]]),
        joint_position_limit_overrides_sim_by_name={
            "wrist_pitch": torch.tensor([-0.9, 0.6]),
            "wrist_roll": torch.tensor([-0.7, 0.7]),
        },
        num_joints=2,
        joint_indices=torch.tensor([0, 2]),
        joint_names=["wrist_roll", "wrist_pitch"],
    )

    ParallelTransmissionArticulation._apply_parallel_actuator_position_limit_overrides(articulation, "test", actuator)

    torch.testing.assert_close(
        articulation.written_limits,
        torch.tensor([[[-0.9, 0.6], [-0.7, 0.7]]]),
    )
    torch.testing.assert_close(articulation.written_joint_ids, torch.tensor([2, 0]))


def test_parallel_actuator_position_limit_overrides_reject_conflicting_merged_limits():
    class _FakeArticulation:
        device = "cpu"
        num_joints = 1

        def __init__(self):
            self._data = SimpleNamespace(joint_pos_limits=torch.tensor([[[-1.0, 1.0]]]))
            self.written_limits = None

        def write_joint_position_limit_to_sim(self, limits, joint_ids):
            self.written_limits = limits

    articulation = _FakeArticulation()
    actuator = SimpleNamespace(
        joint_position_limit_overrides_sim=torch.tensor([[1.2, float("inf")]]),
        num_joints=1,
        joint_indices=torch.tensor([0]),
        joint_names=["joint_0"],
    )

    with pytest.raises(ValueError, match="position limits conflict"):
        ParallelTransmissionArticulation._apply_parallel_actuator_position_limit_overrides(
            articulation, "test", actuator
        )

    assert articulation.written_limits is None
