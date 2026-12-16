# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Sim UI extension for generating parallel-transmission actuator kwargs."""

from .generator import LinkPrimPaths, ParallelTransmissionUsdCfgGenerator

try:
    from .extension import ParallelTransmissionCfgExtension
except ModuleNotFoundError as exc:
    if exc.name not in {"carb", "omni"}:
        raise
    ParallelTransmissionCfgExtension = None

__all__ = [
    "LinkPrimPaths",
    "ParallelTransmissionCfgExtension",
    "ParallelTransmissionUsdCfgGenerator",
]
