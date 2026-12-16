# SPDX-License-Identifier: BSD-3-Clause
"""Project task inventory and config construction; run in a separate process."""

# ruff: noqa: E402

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import pytest

import isaaclab.sim as sim_utils

from isaaclab_tasks.utils import load_cfg_from_registry

import isaaclab_parallel_transmission.tasks  # noqa: F401
from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulationCfg

PROJECT_TASK_IDS = sorted(
    task_id
    for task_id, spec in gym.registry.items()
    if str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("isaaclab_parallel_transmission.tasks.")
)


def test_task_inventory_includes_all_existing_families_and_camera_variants():
    assert len(PROJECT_TASK_IDS) == 94
    assert sum("Velocity" in name for name in PROJECT_TASK_IDS) == 72
    assert sum("Isaac-Bipedal-Leg" in name for name in PROJECT_TASK_IDS) == 6
    assert sum("Franka" in name for name in PROJECT_TASK_IDS) == 8
    assert sum("Agib" in name for name in PROJECT_TASK_IDS) == 8
    assert sum("Camera" in name for name in PROJECT_TASK_IDS) == 2
    assert sum("Schaeffler" in name for name in PROJECT_TASK_IDS) == 78
    assert all("Schaeffler" in name for name in PROJECT_TASK_IDS if "Velocity" in name or "Isaac-Bipedal-Leg" in name)


@pytest.mark.parametrize("task_id", PROJECT_TASK_IDS)
def test_registered_configuration_is_complete_and_does_not_spawn_prims(task_id):
    stage = sim_utils.create_new_stage()
    original_prims = [str(prim.GetPath()) for prim in stage.Traverse()]
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    cfg.scene.num_envs = 1
    cfg.validate()
    assert isinstance(cfg.scene.robot, ParallelTransmissionArticulationCfg)
    assert isinstance(cfg.scene.robot.auto_sync_display_joints, bool)
    assert [str(prim.GetPath()) for prim in stage.Traverse()] == original_prims
