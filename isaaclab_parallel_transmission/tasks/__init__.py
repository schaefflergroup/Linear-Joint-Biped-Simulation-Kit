# SPDX-License-Identifier: BSD-3-Clause
"""Register project tasks. Import after starting Isaac Sim with AppLauncher."""

from .manager_based.locomotion import bipedal_leg  # noqa: F401
from .manager_based.manipulation import bipedal_leg as bipedal_leg_showcase  # noqa: F401
from .manager_based.manipulation import parallel_transmission  # noqa: F401
