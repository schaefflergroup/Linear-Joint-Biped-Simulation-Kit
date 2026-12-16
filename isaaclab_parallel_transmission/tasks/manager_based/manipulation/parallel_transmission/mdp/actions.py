# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms for the parallel-transmission showcase task."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


def _as_action_vector(value: float | Sequence[float], *, device: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim == 0:
        tensor = tensor.repeat(2)
    tensor = tensor.reshape(1, -1)
    if tensor.shape != (1, 2):
        raise ValueError(f"Expected scalar or two action values, got shape {tuple(tensor.shape)}.")
    return tensor


def _as_clip_tensor(value: Sequence[Sequence[float]] | None, *, device: str) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.shape != (2, 2):
        raise ValueError(f"Expected command_clip with shape (2, 2), got {tuple(tensor.shape)}.")
    if torch.any(tensor[:, 0] > tensor[:, 1]):
        raise ValueError("Each command_clip lower bound must be less than or equal to its upper bound.")
    return tensor


def _resolve_env_ids(env_ids: Sequence[int] | torch.Tensor | slice | int | None, *, device: str):
    if env_ids is None:
        return slice(None)
    if isinstance(env_ids, slice):
        return env_ids
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    if isinstance(env_ids, int):
        return torch.tensor([env_ids], dtype=torch.long, device=device)
    return torch.as_tensor(env_ids, dtype=torch.long, device=device)


def _as_action_indices(value: Sequence[int], *, input_action_dim: int, device: str) -> torch.Tensor:
    indices = torch.as_tensor(value, dtype=torch.long, device=device)
    if input_action_dim < 2:
        raise ValueError(f"input_action_dim must be at least 2, got {input_action_dim}.")
    if indices.shape != (2,):
        raise ValueError(f"input_action_indices must contain exactly two indices, got {tuple(indices.shape)}.")
    if torch.any(indices < 0) or torch.any(indices >= input_action_dim):
        raise ValueError(f"input_action_indices {value} must be within input_action_dim {input_action_dim}.")
    return indices


_DIRECT_POSITION_COMMAND_MODES = ("linear_position", "motor_position")
_OUTPUT_JOINT_POSITION_COMMAND_MODE = "output_joint_position"


class ParallelTransmissionActuatorPositionAction(ActionTerm):
    """Actuator-space position action for dual linear or rotary pitch/roll transmissions."""

    cfg: ParallelTransmissionActuatorPositionActionCfg

    def __init__(self, cfg: ParallelTransmissionActuatorPositionActionCfg, env):
        super().__init__(cfg, env)
        if cfg.actuator_name not in self._asset.actuators:
            raise ValueError(
                f"Actuator '{cfg.actuator_name}' was not found on asset '{cfg.asset_name}'."
                f" Available actuators: {list(self._asset.actuators.keys())}."
            )

        self._actuator = self._asset.actuators[cfg.actuator_name]
        if self._actuator.num_joints != 2:
            raise ValueError(
                f"Parallel transmission action requires a two-joint actuator, got {self._actuator.num_joints}."
            )
        if not hasattr(self._actuator, "compute_actuator_state"):
            raise TypeError(
                f"Actuator '{cfg.actuator_name}' does not expose compute_actuator_state()."
                " Use a dual linear or rotary pitch/roll transmission actuator."
            )
        command_mode = getattr(getattr(self._actuator, "cfg", None), "command_mode", None)
        if command_mode not in _DIRECT_POSITION_COMMAND_MODES:
            raise ValueError(
                f"ParallelTransmissionActuatorPositionAction requires actuator '{cfg.actuator_name}' to use a direct"
                f" actuator-space position command mode {tuple(_DIRECT_POSITION_COMMAND_MODES)}, got"
                f" {command_mode!r}. Use an output-joint action such as IK or joint-position control for"
                " joint_position mode, or a dedicated stretch/diff action for stretch_diff mode."
            )

        self._joint_ids = self._actuator.joint_indices
        self._input_action_indices = _as_action_indices(
            cfg.input_action_indices, input_action_dim=cfg.input_action_dim, device=self.device
        )

        self._raw_actions = torch.zeros(self.num_envs, cfg.input_action_dim, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._manual_commands = torch.zeros_like(self._processed_actions)
        self._manual_command_enabled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._scale = _as_action_vector(cfg.scale, device=self.device)
        self._use_current_position_as_offset = cfg.offset is None
        self._offset = torch.zeros(self.num_envs, 2, device=self.device)
        if cfg.offset is not None:
            self._offset[:] = _as_action_vector(cfg.offset, device=self.device)
        self._command_clip = _as_clip_tensor(cfg.command_clip, device=self.device)

        self.reset()

    @property
    def action_dim(self) -> int:
        return self.cfg.input_action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def asset(self):
        """The articulation controlled by this action term."""

        return self._asset

    @property
    def actuator(self):
        """The controlled parallel-transmission actuator."""

        return self._actuator

    @property
    def manual_commands(self) -> torch.Tensor:
        """Manual actuator-space commands used by the UI override path."""

        return self._manual_commands

    @property
    def manual_command_enabled(self) -> torch.Tensor:
        """Mask of environments currently controlled by manual UI commands."""

        return self._manual_command_enabled

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions.to(device=self.device)
        self._processed_actions[:] = self._processed_actions_from_raw()
        self._apply_manual_override()

    def apply_actions(self):
        self._apply_manual_override()
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | int | None = None) -> None:
        env_ids = self._resolve_env_ids(env_ids)
        self._raw_actions[env_ids] = 0.0
        current_position = None
        if self._use_current_position_as_offset or self.cfg.use_current_position_on_reset:
            current_position = self._current_actuator_position()
        if self._use_current_position_as_offset:
            self._offset[env_ids] = current_position[env_ids]
        if self.cfg.use_current_position_on_reset:
            self._processed_actions[env_ids] = current_position[env_ids]
        else:
            self._processed_actions[env_ids] = self._offset[env_ids]
        self._manual_commands[env_ids] = self._processed_actions[env_ids]
        self._manual_command_enabled[env_ids] = False

    def set_manual_command(
        self, command: torch.Tensor | Sequence[float], env_ids: Sequence[int] | torch.Tensor | slice | int | None = None
    ) -> None:
        """Set UI/manual actuator-space position targets.

        Args:
            command: Command tensor with shape ``(2,)`` or ``(num_envs, 2)``.
            env_ids: Environment ids to update. Defaults to all environments.
        """

        env_ids = self._resolve_env_ids(env_ids)
        if not self.cfg.manual_control:
            raise RuntimeError("Manual actuator-space commands are disabled for this action term.")
        command_tensor = torch.as_tensor(command, dtype=self._processed_actions.dtype, device=self.device)
        if command_tensor.ndim == 1:
            if command_tensor.numel() != 2:
                raise ValueError(f"Expected manual command width 2, got {tuple(command_tensor.shape)}.")
            command_tensor = command_tensor.view(1, 2)
        elif command_tensor.ndim != 2:
            raise ValueError(f"Expected manual command shape (2,) or (N, 2), got {tuple(command_tensor.shape)}.")
        if command_tensor.shape[-1] != 2:
            raise ValueError(f"Expected manual command width 2, got {tuple(command_tensor.shape)}.")
        target = self._manual_commands[env_ids]
        if command_tensor.shape[0] == 1 and target.shape[0] != 1:
            command_tensor = command_tensor.expand_as(target)
        elif command_tensor.shape != target.shape:
            raise ValueError(
                f"Manual command shape {tuple(command_tensor.shape)} does not match target {tuple(target.shape)}."
            )
        self._manual_commands[env_ids] = command_tensor
        self._manual_command_enabled[env_ids] = True
        self._apply_manual_override()

    def clear_manual_command(self, env_ids: Sequence[int] | torch.Tensor | slice | int | None = None) -> None:
        """Release UI/manual overrides for the selected environments."""

        env_ids = self._resolve_env_ids(env_ids)
        self._manual_command_enabled[env_ids] = False
        self._processed_actions[env_ids] = self._processed_actions_from_raw()[env_ids]
        self._apply_manual_override()

    def _current_actuator_position(self) -> torch.Tensor:
        joint_pos = self._asset.data.joint_pos[:, self._joint_ids]
        position, _, _ = self._actuator.compute_actuator_state(joint_pos)
        return position

    def _processed_actions_from_raw(self) -> torch.Tensor:
        command_actions = self._raw_actions.index_select(dim=1, index=self._input_action_indices)
        return self._clip_commands(command_actions * self._scale + self._offset)

    def _clip_commands(self, commands: torch.Tensor) -> torch.Tensor:
        if self._command_clip is None:
            return commands
        return torch.maximum(torch.minimum(commands, self._command_clip[:, 1]), self._command_clip[:, 0])

    def _apply_command_clip(self) -> None:
        self._processed_actions[:] = self._clip_commands(self._processed_actions)

    def _resolve_env_ids(self, env_ids: Sequence[int] | torch.Tensor | slice | int | None):
        return _resolve_env_ids(env_ids, device=self.device)

    def _apply_manual_override(self) -> None:
        if not torch.any(self._manual_command_enabled):
            return
        manual_commands = self._clip_commands(self._manual_commands)
        self._manual_commands[:] = manual_commands
        self._processed_actions[self._manual_command_enabled] = manual_commands[self._manual_command_enabled]


@configclass
class ParallelTransmissionActuatorPositionActionCfg(ActionTermCfg):
    """Configuration for direct actuator-space position commands."""

    class_type: type[ActionTerm] = ParallelTransmissionActuatorPositionAction
    """The action term class."""

    actuator_name: str = "parallel_transmission"
    """Name of the parallel-transmission actuator in the articulation actuator map."""

    scale: float | Sequence[float] = 1.0
    """Scale applied to incoming normalized actions before writing actuator-space position targets."""

    offset: float | Sequence[float] | None = 0.0
    """Offset applied after scaling incoming actions.

    Set to ``None`` to use the current actuator-space position as the per-environment neutral offset at reset.
    """

    command_clip: Sequence[Sequence[float]] | None = None
    """Optional actuator-space command limits with shape ``(2, 2)``."""

    use_current_position_on_reset: bool = True
    """Initialize targets from the current actuator-space state on reset."""

    manual_control: bool = True
    """Whether the UI may override incoming action values for selected environments."""

    input_action_dim: int = 2
    """Width of the raw action slice accepted by this term.

    Keep this at ``2`` when composing it after another action term. The full environment action width is the
    sum of all active action terms.
    """

    input_action_indices: Sequence[int] = (0, 1)
    """Two raw action channels interpreted as the parallel-transmission actuator commands."""


class ParallelTransmissionSe3WristOutputJointPositionAction(ActionTerm):
    """Pitch/roll-only SE(3) keyboard action for a parallel-transmission wrist."""

    cfg: ParallelTransmissionSe3WristOutputJointPositionActionCfg

    def __init__(self, cfg: ParallelTransmissionSe3WristOutputJointPositionActionCfg, env):
        super().__init__(cfg, env)
        if cfg.actuator_name not in self._asset.actuators:
            raise ValueError(
                f"Actuator '{cfg.actuator_name}' was not found on asset '{cfg.asset_name}'."
                f" Available actuators: {list(self._asset.actuators.keys())}."
            )

        self._actuator = self._asset.actuators[cfg.actuator_name]
        if self._actuator.num_joints != 2:
            raise ValueError(
                f"SE3 wrist action requires a two-joint parallel-transmission actuator, got"
                f" {self._actuator.num_joints}."
            )
        command_mode = getattr(getattr(self._actuator, "cfg", None), "command_mode", None)
        if command_mode != _OUTPUT_JOINT_POSITION_COMMAND_MODE:
            raise ValueError(
                f"ParallelTransmissionSe3WristOutputJointPositionAction requires actuator '{cfg.actuator_name}' to"
                f" use command_mode={_OUTPUT_JOINT_POSITION_COMMAND_MODE!r}, got {command_mode!r}."
            )

        model_joint_names = getattr(self._actuator, "model_joint_names", None)
        if model_joint_names is None:
            model_joint_names = getattr(self._actuator.cfg, "output_joint_names", None)
        if model_joint_names is None:
            model_joint_names = self._actuator.joint_names
        model_joint_names = list(model_joint_names)
        if sorted(model_joint_names) != sorted(self._actuator.joint_names):
            raise ValueError(
                f"Actuator '{cfg.actuator_name}' output_joint_names must contain the same joints as its actuator"
                f" group. Got output_joint_names={model_joint_names} and joint_names={self._actuator.joint_names}."
            )
        self._joint_ids, resolved_joint_names = self._asset.find_joints(model_joint_names, preserve_order=True)
        if resolved_joint_names != model_joint_names:
            raise ValueError(
                f"Failed to resolve actuator '{cfg.actuator_name}' output joints in model order."
                f" Expected {model_joint_names}, got {resolved_joint_names}."
            )
        self._input_action_indices = _as_action_indices(
            cfg.input_action_indices, input_action_dim=cfg.input_action_dim, device=self.device
        )
        self._raw_actions = torch.zeros(self.num_envs, cfg.input_action_dim, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._command_position = torch.zeros_like(self._processed_actions)
        self._scale = _as_action_vector(cfg.scale, device=self.device)
        self._command_clip = _as_clip_tensor(cfg.command_clip, device=self.device)

        self.reset()

    @property
    def action_dim(self) -> int:
        return self.cfg.input_action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def actuator(self):
        """The controlled parallel-transmission actuator."""

        return self._actuator

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions.to(device=self.device)
        deltas = self._raw_actions.index_select(dim=1, index=self._input_action_indices) * self._scale
        self._command_position[:] = self._clip_commands(self._command_position + deltas)
        self._processed_actions[:] = self._command_position

    def apply_actions(self):
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | int | None = None) -> None:
        env_ids = _resolve_env_ids(env_ids, device=self.device)
        self._raw_actions[env_ids] = 0.0
        if self.cfg.use_current_position_on_reset:
            self._command_position[env_ids] = self._current_joint_position()[env_ids]
        else:
            self._command_position[env_ids] = 0.0
        self._command_position[env_ids] = self._clip_commands(self._command_position[env_ids])
        self._processed_actions[env_ids] = self._command_position[env_ids]

    def _current_joint_position(self) -> torch.Tensor:
        return self._asset.data.joint_pos[:, self._joint_ids]

    def _clip_commands(self, commands: torch.Tensor) -> torch.Tensor:
        if self._command_clip is None:
            return commands
        return torch.maximum(torch.minimum(commands, self._command_clip[:, 1]), self._command_clip[:, 0])


@configclass
class ParallelTransmissionSe3WristOutputJointPositionActionCfg(ActionTermCfg):
    """Configuration for pitch/roll-only SE(3) keyboard output-joint commands."""

    class_type: type[ActionTerm] = ParallelTransmissionSe3WristOutputJointPositionAction
    """The action term class."""

    actuator_name: str = "parallel_transmission"
    """Name of the parallel-transmission actuator in the articulation actuator map."""

    scale: float | Sequence[float] = 1.0
    """Scale applied to selected SE(3) rotation channels before integrating the held output-joint target."""

    command_clip: Sequence[Sequence[float]] | None = None
    """Optional output joint command limits with shape ``(2, 2)`` in actuator output order."""

    use_current_position_on_reset: bool = True
    """Initialize output joint targets from current joint positions on reset."""

    input_action_dim: int = 6
    """Width of the raw SE(3) keyboard command.

    The default matches ``Se3KeyboardCfg(gripper_term=False)``: ``[x, y, z, rx, ry, rz]``.
    """

    input_action_indices: Sequence[int] = (4, 3)
    """SE(3) channels mapped into output joint order ``[pitch, roll]``.

    The default maps keyboard pitch ``ry`` to ``wrist_pitch`` and keyboard roll ``rx`` to ``wrist_roll``.
    """
