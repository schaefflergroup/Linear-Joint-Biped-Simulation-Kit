# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""SE(3) input channels interpreted as held physical leg joint targets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
)


class BipedalLegSe3JointPositionAction(ActionTerm):
    """Map six keyboard channels into four transmission outputs or a full six-DOF leg.

    Like the wrist showcase, commands are increments per environment step, not
    Cartesian poses or velocities. Sign/offset conversion belongs to the actuators.
    """

    cfg: BipedalLegSe3JointPositionActionCfg

    def __init__(self, cfg: BipedalLegSe3JointPositionActionCfg, env):
        super().__init__(cfg, env)
        num_joints = len(cfg.joint_names)
        if num_joints not in (4, 6) or len(set(cfg.joint_names)) != num_joints:
            raise ValueError("Bipedal leg action requires four distinct output joints or six distinct leg joints.")
        count = "four" if num_joints == 4 else "six"
        indices = cfg.input_action_indices
        if (
            len(indices) != num_joints
            or len(set(indices)) != num_joints
            or any(type(i) is not int or not 0 <= i < 6 for i in indices)
        ):
            raise ValueError(
                f"input_action_indices must select {count} distinct integer channels from the six SE(3) inputs."
            )
        if len(cfg.scale) != num_joints or not all(math.isfinite(value) for value in cfg.scale):
            raise ValueError(f"scale must contain {count} finite joint-increment scales.")

        self._joint_ids, resolved_names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        if resolved_names != list(cfg.joint_names):
            raise ValueError(f"Could not resolve leg output joints in order: {cfg.joint_names}; got {resolved_names}.")

        # In a six-DOF leg, the two direct hip joints precede the four transmission outputs.
        transmission_joints = cfg.joint_names[-4:]
        four_bar_types = (LinearFourBarRevoluteActuatorCfg, FastLinearFourBarRevoluteActuatorCfg)
        groups = (
            ("hip_pitch", transmission_joints[:1], four_bar_types),
            ("knee_pitch", transmission_joints[1:2], four_bar_types),
            ("ankle", transmission_joints[2:], (DualLinearPitchRollActuatorCfg, FastDualLinearPitchRollActuatorCfg)),
        )
        for name, joint_names, cfg_types in groups:
            name = f"{cfg.actuator_prefix}{name}"
            actuator = self._asset.actuators.get(name)
            if actuator is None or not isinstance(actuator.cfg, cfg_types):
                type_names = " or ".join(cfg_type.__name__ for cfg_type in cfg_types)
                raise ValueError(f"Leg actuator '{name}' requires a calibrated {type_names}.")
            if actuator.cfg.command_mode != "output_joint_position":
                raise ValueError(f"Leg actuator '{name}' must use command_mode='output_joint_position'.")
            if set(actuator.joint_names) != set(joint_names):
                raise ValueError(f"Leg actuator '{name}' must own exactly {list(joint_names)}.")
        for joint_name in cfg.joint_names:
            owners = [name for name, actuator in self._asset.actuators.items() if joint_name in actuator.joint_names]
            if len(owners) != 1:
                raise ValueError(f"Output joint '{joint_name}' must have exactly one actuator owner; got {owners}.")

        self._input_indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        self._scale = torch.tensor(cfg.scale, device=self.device)
        self._raw_actions = torch.zeros(self.num_envs, 6, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, num_joints, device=self.device)
        self.reset()

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        delta = self._raw_actions.index_select(1, self._input_indices) * self._scale
        # Clip the held state itself so continuing to press at a limit cannot wind up the target.
        self._processed_actions[:] = self._clip(self._processed_actions + delta)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[env_ids] = 0.0
        measured_position = self._asset.data.joint_pos[:, self._joint_ids]
        self._processed_actions[env_ids] = self._clip(measured_position)[env_ids]

    def _clip(self, position: torch.Tensor) -> torch.Tensor:
        # These are physical simulator limits, already converted by the transmission articulation.
        limits = self._asset.data.joint_pos_limits[:, self._joint_ids]
        return position.clamp(min=limits[..., 0], max=limits[..., 1])


@configclass
class BipedalLegSe3JointPositionActionCfg(ActionTermCfg):
    """Six inputs, four or six physical output targets, and no gripper or Cartesian IK."""

    class_type: type[ActionTerm] = BipedalLegSe3JointPositionAction
    joint_names: list[str] = MISSING
    """Hip-pitch, knee-pitch, ankle-pitch, ankle-roll; optionally preceded by hip-roll and hip-yaw."""

    actuator_prefix: str = ""
    """Prefix of the hip_pitch, knee_pitch, and ankle actuator groups, e.g. ``right_``."""

    input_action_indices: tuple[int, ...] = (0, 1, 4, 3)
    """One SE(3) channel index per joint; defaults to x, y, ry, rx for the four-output leg."""

    scale: tuple[float, ...] = (0.1, 0.1, 0.25, 0.25)
    """At the configured keyboard sensitivities, each isolated key adds 0.005 rad per environment step."""
