# SPDX-License-Identifier: BSD-3-Clause
"""Packaged USD and robot configuration contracts; run this file in its own process."""

# ruff: noqa: E402

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

from pathlib import Path

import pytest
import torch

from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils

from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulation
from isaaclab_parallel_transmission.assets import ROBOT_ASSET_DIR
from isaaclab_parallel_transmission.robots import (
    AGIB_X1_WRIST_CFG,
    SCHAEFFLER_BIPEDAL_LEG_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG,
)


@pytest.mark.parametrize(
    "cfg",
    (
        SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG,
        SCHAEFFLER_BIPEDAL_LEG_CFG,
        SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG,
        AGIB_X1_WRIST_CFG,
    ),
)
def test_robot_configuration_and_layers_are_project_owned(cfg):
    cfg = cfg.replace(prim_path="/World/Robot")
    cfg.validate()
    assert cfg.class_type is ParallelTransmissionArticulation
    root = Path(ROBOT_ASSET_DIR).resolve()
    assert Path(cfg.spawn.usd_path).resolve().is_relative_to(root)
    stage = Usd.Stage.Open(cfg.spawn.usd_path)
    assert stage and stage.GetDefaultPrim()
    if "bipedal" in Path(cfg.spawn.usd_path).parts:
        assert stage.GetDefaultPrim().GetName().startswith("schaeffler_")
    for prim in stage.Traverse():
        assert "fip" not in str(prim.GetPath()).lower()
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for target in joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets():
                assert stage.GetPrimAtPath(target), target
    assert any(prim.IsA(UsdPhysics.RevoluteJoint) for prim in stage.Traverse())
    assert all(Path(layer.realPath).resolve().is_relative_to(root) for layer in stage.GetUsedLayers() if layer.realPath)


def test_floating_usd_has_no_enabled_world_fixed_joint():
    stage = Usd.Stage.Open(SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG.spawn.usd_path)
    world_constraints = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            if joint.GetJointEnabledAttr().Get() and (
                not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets()
            ):
                world_constraints.append(str(prim.GetPath()))
    assert not world_constraints, world_constraints


@pytest.mark.parametrize(
    "cfg",
    (
        SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG,
        SCHAEFFLER_BIPEDAL_LEG_CFG,
        SCHAEFFLER_BIPEDAL_LEG_LOCOMOTION_CFG,
        AGIB_X1_WRIST_CFG,
    ),
)
def test_relocated_robot_spawns_and_steps_on_clean_base(cfg):
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.001, device="cpu", use_fabric=False))
    # As in upstream articulation tests, do not enter the interactive Stop/render loop at teardown.
    sim._app_control_on_stop_handle = None
    try:
        robot = ParallelTransmissionArticulation(cfg.replace(prim_path="/World/Robot"))
        sim.reset()
        robot.reset()
        robot.set_joint_position_target(robot.data.default_joint_pos)
        for _ in range(5):
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(sim.get_physics_dt())
        assert robot.num_joints > 0
        assert torch.isfinite(robot.data.joint_pos).all()
        assert torch.isfinite(robot.data.joint_vel).all()
        assert torch.isfinite(robot.data.applied_torque).all()
    finally:
        sim.stop()
        sim.clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
