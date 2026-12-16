# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the parallel-transmission articulation specialization."""

from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.utils import configclass

from .parallel_transmission_articulation import ParallelTransmissionArticulation


@configclass
class ParallelTransmissionArticulationCfg(ArticulationCfg):
    """Configuration for an articulation containing Type 1/2/3 transmission actuators."""

    class_type: type = ParallelTransmissionArticulation

    auto_sync_display_joints: bool = False
    """Use current-step transmission telemetry to drive display joints in this articulation.

    Transmission groups are computed before their display drives, independent of config ordering.
    This avoids an additional kinematic solve in task actions. Separate display articulations still
    require an external synchronization helper. Fast actuators have no display targets.
    """
