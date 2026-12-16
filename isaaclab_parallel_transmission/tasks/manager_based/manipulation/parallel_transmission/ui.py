# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UI window for the parallel-transmission manipulator showcase."""


class ParallelTransmissionShowcaseWindow:
    """Lazy wrapper for the GUI-only showcase window implementation."""

    def __new__(cls, *args, **kwargs):
        from ._showcase_window import ParallelTransmissionShowcaseWindowImpl

        return ParallelTransmissionShowcaseWindowImpl(*args, **kwargs)
