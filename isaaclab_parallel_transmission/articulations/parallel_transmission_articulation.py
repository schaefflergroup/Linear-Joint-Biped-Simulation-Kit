# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Articulation support specific to the Type 1/2/3 transmission actuators."""

from __future__ import annotations

import torch

from isaaclab.actuators import ActuatorBase
from isaaclab.assets.articulation.articulation import Articulation
from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuator,
    DualRotaryCrankPitchRollActuator,
    FastDualLinearPitchRollActuator,
    FastDualRotaryCrankPitchRollActuator,
    FastLinearFourBarRevoluteActuator,
    FastLinearThreeBarRevoluteActuator,
    LinearFourBarRevoluteActuator,
    LinearThreeBarRevoluteActuator,
)

_TRANSMISSION_ACTUATOR_TYPES = (
    LinearThreeBarRevoluteActuator,
    LinearFourBarRevoluteActuator,
    FastLinearThreeBarRevoluteActuator,
    FastLinearFourBarRevoluteActuator,
    DualLinearPitchRollActuator,
    DualRotaryCrankPitchRollActuator,
    FastDualLinearPitchRollActuator,
    FastDualRotaryCrankPitchRollActuator,
)


class ParallelTransmissionArticulation(Articulation):
    """Articulation with Type 1/2/3 limits and optional current-step display synchronization.

    The generic :class:`Articulation` deliberately has no knowledge of the custom transmission actuator API.
    Assets using these actuators must opt into this class through their articulation configuration.
    """

    def _process_actuators_cfg(self) -> None:
        super()._process_actuators_cfg()

        for actuator_name, actuator in self.actuators.items():
            if isinstance(actuator, _TRANSMISSION_ACTUATOR_TYPES):
                self._apply_parallel_actuator_position_limit_overrides(actuator_name, actuator)

        self._transmission_display_joint_ids: dict[str, list[int]] = {}
        if self.cfg.auto_sync_display_joints:
            transmission_outputs = {
                name
                for actuator in self.actuators.values()
                if isinstance(actuator, _TRANSMISSION_ACTUATOR_TYPES)
                for name in actuator.joint_names
            }
            display_names: set[str] = set()
            for actuator_name, actuator in self.actuators.items():
                if not isinstance(actuator, _TRANSMISSION_ACTUATOR_TYPES):
                    continue
                names = getattr(actuator, "display_joint_names", ())
                if not names:
                    continue
                if transmission_outputs.intersection(names) or display_names.intersection(names):
                    raise ValueError(
                        "Automatically synchronized display joints must have disjoint transmission targets."
                    )
                joint_ids, resolved_names = self.find_joints(names, preserve_order=True)
                if list(names) != resolved_names:
                    raise ValueError(f"Cannot resolve display joints for actuator '{actuator_name}': {names}.")
                self._transmission_display_joint_ids[actuator_name] = joint_ids
                display_names.update(names)

    def _apply_actuator_model(self) -> None:
        if not self._transmission_display_joint_ids:
            super()._apply_actuator_model()
            return
        # Force computation already records display targets from the same measured q/qd. Feed
        # these to the display drives before they compute, without a cross-step kinematics cache.
        for name, joint_ids in self._transmission_display_joint_ids.items():
            actuator = self.actuators[name]
            self._apply_actuator_model_to_group(actuator)
            _, position, velocity = actuator.get_display_joint_state()
            self.set_joint_position_target(position, joint_ids=joint_ids)
            self.set_joint_velocity_target(velocity, joint_ids=joint_ids)
        for name, actuator in self.actuators.items():
            if name not in self._transmission_display_joint_ids:
                self._apply_actuator_model_to_group(actuator)

    def _apply_actuator_model_to_group(self, actuator: ActuatorBase) -> None:
        """Mirror upstream per-group dispatch locally, keeping the base Articulation unmodified."""
        # prepare input for actuator model based on cached data
        # TODO : A tensor dict would be nice to do the indexing of all tensors together
        control_action = ArticulationActions(
            joint_positions=self._data.joint_pos_target[:, actuator.joint_indices],
            joint_velocities=self._data.joint_vel_target[:, actuator.joint_indices],
            joint_efforts=self._data.joint_effort_target[:, actuator.joint_indices],
            joint_indices=actuator.joint_indices,
        )
        # compute joint command from the actuator model
        control_action = actuator.compute(
            control_action,
            joint_pos=self._data.joint_pos[:, actuator.joint_indices],
            joint_vel=self._data.joint_vel[:, actuator.joint_indices],
        )
        # update targets (these are set into the simulation)
        if control_action.joint_positions is not None:
            self._joint_pos_target_sim[:, actuator.joint_indices] = control_action.joint_positions
        if control_action.joint_velocities is not None:
            self._joint_vel_target_sim[:, actuator.joint_indices] = control_action.joint_velocities
        if control_action.joint_efforts is not None:
            self._joint_effort_target_sim[:, actuator.joint_indices] = control_action.joint_efforts
        # update state of the actuator model
        # -- torques
        self._data.computed_torque[:, actuator.joint_indices] = actuator.computed_effort
        self._data.applied_torque[:, actuator.joint_indices] = actuator.applied_effort
        # -- actuator data
        self._data.soft_joint_vel_limits[:, actuator.joint_indices] = actuator.velocity_limit
        # TODO: find a cleaner way to handle gear ratio. Only needed for variable gear ratio actuators.
        if hasattr(actuator, "gear_ratio"):
            self._data.gear_ratio[:, actuator.joint_indices] = actuator.gear_ratio

    def _apply_parallel_actuator_position_limit_overrides(self, actuator_name: str, actuator: ActuatorBase) -> None:
        """Merge a transmission actuator's finite physical limits into its PhysX DOF limits."""
        named_overrides = getattr(actuator, "joint_position_limit_overrides_sim_by_name", None)
        if named_overrides is not None:
            override_joint_names = list(named_overrides)
            if len(override_joint_names) != actuator.num_joints or set(override_joint_names) != set(
                actuator.joint_names
            ):
                raise ValueError(
                    f"Actuator group '{actuator_name}' returned named joint-position limit overrides for "
                    f"{override_joint_names}; expected exactly {actuator.joint_names}."
                )
            overrides = torch.stack([named_overrides[name] for name in override_joint_names])
            unknown_joint_names = [name for name in override_joint_names if name not in self.joint_names]
            if unknown_joint_names:
                raise ValueError(
                    f"Actuator group '{actuator_name}' returned position-limit overrides for unknown joints "
                    f"{unknown_joint_names}."
                )
            group_joint_ids = torch.tensor(
                [self.joint_names.index(name) for name in override_joint_names],
                device=self.device,
                dtype=torch.long,
            )
        else:
            overrides = actuator.joint_position_limit_overrides_sim
            override_joint_names = list(actuator.joint_names)
            if isinstance(actuator.joint_indices, slice):
                group_joint_ids = torch.arange(self.num_joints, device=self.device)[actuator.joint_indices]
            else:
                group_joint_ids = torch.as_tensor(actuator.joint_indices, device=self.device, dtype=torch.long)

        if overrides.shape != (actuator.num_joints, 2):
            raise ValueError(
                f"Actuator group '{actuator_name}' returned joint-position limit overrides with shape "
                f"{tuple(overrides.shape)}; expected ({actuator.num_joints}, 2)."
            )

        overrides = overrides.to(device=self.device, dtype=self._data.joint_pos_limits.dtype)
        limited_group_ids = torch.nonzero(torch.isfinite(overrides).any(dim=-1), as_tuple=False).flatten()
        if limited_group_ids.numel() == 0:
            return

        joint_ids = group_joint_ids[limited_group_ids]
        selected_overrides = overrides[limited_group_ids]
        current_limits = self._data.joint_pos_limits[:, joint_ids, :]
        merged_limits = torch.where(
            torch.isfinite(selected_overrides).unsqueeze(0), selected_overrides.unsqueeze(0), current_limits
        )
        if torch.any(merged_limits[..., 0] > merged_limits[..., 1]):
            joint_names = [override_joint_names[index] for index in limited_group_ids.cpu().tolist()]
            raise ValueError(
                f"Actuator group '{actuator_name}' position limits conflict with the authored limits for joints "
                f"{joint_names}. Converted limits: {selected_overrides.cpu().tolist()}."
            )
        self.write_joint_position_limit_to_sim(merged_limits, joint_ids=joint_ids)
