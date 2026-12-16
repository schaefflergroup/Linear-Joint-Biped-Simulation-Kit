# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded joint/actuator commands with optional physics-rate linkage display updates."""

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

from isaaclab_parallel_transmission.tasks.common.mdp.events import (
    sync_parallel_transmission_display_joints,
)


class SchaefflerJointPositionAction(JointPositionAction):
    cfg: "SchaefflerJointPositionActionCfg"

    def refresh_default_offsets(self, env_ids=None) -> None:
        """Refresh radian offsets after output-joint calibration randomization."""
        if not self.cfg.use_default_offset:
            raise ValueError("Joint-zero randomization requires use_default_offset=True.")
        indices = slice(None) if env_ids is None else env_ids
        self._offset[indices] = self._asset.data.default_joint_pos[indices][:, self._joint_ids]

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        self._processed_actions.clamp_(min=limits[..., 0], max=limits[..., 1])

    def apply_actions(self) -> None:
        super().apply_actions()
        # Opt-in articulations synchronize from the actuator's force computation later in this
        # same physics substep. Keep the helper for assets without that integration.
        if not getattr(self._asset.cfg, "auto_sync_display_joints", False):
            for actuator_name in self.cfg.transmission_names:
                sync_parallel_transmission_display_joints(self._env, None, self.cfg.asset_name, actuator_name)


@configclass
class SchaefflerJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = SchaefflerJointPositionAction
    transmission_names: tuple[str, ...] = ()


class SchaefflerLinearPositionAction(JointPositionAction):
    """Hip roll/yaw angles plus direct transmission lengths, offset from the nominal pose.

    The two ankle action slots mean actuator branches 0/1, not pitch/roll angles.
    Physics/observation joint coordinates remain unchanged. Command buffer slots
    are reordered into each actuator's group order independently of USD DOF order.
    """

    cfg: "SchaefflerLinearPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not cfg.use_default_offset:
            raise ValueError("Schaeffler linear-position actions require use_default_offset=True.")
        self._command_joint_ids = list(self._joint_ids)
        self._command_limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids].clone()
        for name in cfg.linear_actuator_names:
            actuator = self._asset.actuators[name]
            if actuator.cfg.command_mode != "linear_position":
                raise ValueError(f"Actuator {name!r} must use command_mode='linear_position'.")
            names = getattr(actuator.cfg, "output_joint_names", None) or actuator.joint_names
            columns = [self._joint_names.index(name) for name in names]
            group_ids = actuator.joint_indices
            self._command_limits[:, columns] = actuator.length_limit
            for column, joint_id in zip(columns, group_ids):
                self._command_joint_ids[column] = int(joint_id)
        self.refresh_default_offsets()
        self._processed_actions.copy_(self._offset)

    def refresh_default_offsets(self, env_ids=None) -> None:
        """Map calibrated output angles into ordinary-hip radians and transmission metres."""
        offsets = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        for name in self.cfg.linear_actuator_names:
            actuator = self._asset.actuators[name]
            names = getattr(actuator.cfg, "output_joint_names", None) or actuator.joint_names
            columns = [self._joint_names.index(name) for name in names]
            offsets[:, columns], _ = actuator.compute_control_state(
                self._asset.data.default_joint_pos[:, actuator.joint_indices]
            )
        indices = slice(None) if env_ids is None else env_ids
        self._offset[indices] = offsets[indices]

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        # Transmission limits are metres; only ordinary hip limits are radians.
        self._processed_actions.clamp_(min=self._command_limits[..., 0], max=self._command_limits[..., 1])

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self.processed_actions, joint_ids=self._command_joint_ids)
        if not getattr(self._asset.cfg, "auto_sync_display_joints", False):
            for actuator_name in self.cfg.transmission_names:
                sync_parallel_transmission_display_joints(self._env, None, self.cfg.asset_name, actuator_name)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        indices = slice(None) if env_ids is None else env_ids
        self._processed_actions[indices] = self._offset[indices]
        # reset_scene_to_default writes physical angles into the shared target
        # buffer. Replace transmission entries with lengths before any stepping.
        self._asset.set_joint_position_target(
            self.processed_actions[indices], joint_ids=self._command_joint_ids, env_ids=env_ids
        )


@configclass
class SchaefflerLinearPositionActionCfg(SchaefflerJointPositionActionCfg):
    class_type: type = SchaefflerLinearPositionAction
    linear_actuator_names: tuple[str, ...] = ()
