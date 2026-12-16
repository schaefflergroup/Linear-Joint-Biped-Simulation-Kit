# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Scalar linkage diagnostics alongside the existing ankle matrix diagnostics."""

import torch

from isaaclab_parallel_transmission.tasks.common.mdp.observations import _compute_actuator_state


def four_bar_health(env, actuator_name: str, asset_name: str = "robot") -> torch.Tensor:
    """Return [d(length)/d(angle), closure margin, closure denominator, singular flag].

    The final flag includes unreachable closure and toggle singularity as well as
    small transmission leverage. A Type 1B Jacobian is scalar, not a 2x2 matrix.
    """

    _, _, jacobian = _compute_actuator_state(env, asset_name, actuator_name)
    actuator = env.scene[asset_name].actuators[actuator_name]
    return torch.stack(
        (
            jacobian[:, 0],
            actuator.reachability_margin,
            actuator.constraint_denominator,
            actuator.is_singular.to(dtype=jacobian.dtype),
        ),
        dim=-1,
    )
