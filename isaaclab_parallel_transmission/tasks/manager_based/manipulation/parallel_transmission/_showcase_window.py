# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UI window for the parallel-transmission manipulator showcase."""

from __future__ import annotations

import math
import time
import weakref

import torch

import omni.ui as omni_ui
from isaacsim.gui.components import ui_utils
from omni.kit import app as omni_kit_app

from isaaclab.envs.ui.manager_based_rl_env_window import ManagerBasedRLEnvWindow

from .mdp.actions import ParallelTransmissionActuatorPositionAction


class ParallelTransmissionShowcaseWindowImpl(ManagerBasedRLEnvWindow):
    """Environment window with direct actuator-space controls and transmission telemetry."""

    def __init__(self, env, window_name: str = "Parallel Transmission Showcase"):
        self._parallel_action_terms: list[tuple[str, ParallelTransmissionActuatorPositionAction]] = []
        self._selected_term_index = 0
        self._selected_env_index = 0
        self._target_models: list[omni_ui.AbstractValueModel] = []
        self._readout_labels: dict[str, omni_ui.Label] = {}
        self._target_prefix = "Actuator"
        self._updating_targets = False
        self._control_state_label: omni_ui.Label | None = None
        self._update_subscription = None
        self._transmission_window = None
        self._readout_update_period = 0.1
        self._last_readout_update_time = -math.inf

        super().__init__(env, window_name)

        self._parallel_action_terms = self._find_parallel_action_terms()
        self._build_transmission_window()

        app_interface = omni_kit_app.get_app_interface()
        self._update_subscription = app_interface.get_post_update_event_stream().create_subscription_to_pop(
            lambda event, obj=weakref.proxy(self): obj._update_parallel_transmission_readouts(event)
        )
        self._set_target_models_from_selected_env()
        self._update_parallel_transmission_readouts(force=True)

    def __del__(self):
        if getattr(self, "_update_subscription", None) is not None:
            self._update_subscription.unsubscribe()
            self._update_subscription = None
        if getattr(self, "_transmission_window", None) is not None:
            self._transmission_window.visible = False
            self._transmission_window.destroy()
            self._transmission_window = None
        super().__del__()

    def _find_parallel_action_terms(self) -> list[tuple[str, ParallelTransmissionActuatorPositionAction]]:
        terms: list[tuple[str, ParallelTransmissionActuatorPositionAction]] = []
        if not hasattr(self.env, "action_manager"):
            return terms
        for term_name in self.env.action_manager.active_terms:
            term = self.env.action_manager.get_term(term_name)
            if isinstance(term, ParallelTransmissionActuatorPositionAction):
                terms.append((term_name, term))
        return terms

    def _build_transmission_window(self) -> None:
        """Build a dedicated visible window for the actuator showcase controls."""
        self._transmission_window = omni_ui.Window(
            "Parallel Transmission Showcase",
            width=520,
            height=700,
            visible=True,
            dock_preference=omni_ui.DockPreference.RIGHT_TOP,
        )
        with self._transmission_window.frame:
            with omni_ui.VStack(spacing=5, height=0):
                self._build_parallel_transmission_frame()

    def _selected_action_term(self) -> ParallelTransmissionActuatorPositionAction | None:
        if len(self._parallel_action_terms) == 0:
            return None
        self._selected_term_index = min(max(self._selected_term_index, 0), len(self._parallel_action_terms) - 1)
        return self._parallel_action_terms[self._selected_term_index][1]

    def _selected_asset_actuator(self):
        term = self._selected_action_term()
        if term is not None:
            return term.asset, term.actuator
        try:
            asset = self.env.scene["robot"]
        except Exception:
            return None
        actuator = asset.actuators.get("parallel_transmission")
        if actuator is None:
            return None
        return asset, actuator

    def _selected_env_ids(self, term: ParallelTransmissionActuatorPositionAction) -> torch.Tensor:
        env_index = min(max(self._selected_env_index, 0), self.env.num_envs - 1)
        self._selected_env_index = env_index
        return torch.tensor([env_index], dtype=torch.long, device=term.processed_actions.device)

    def _build_parallel_transmission_frame(self) -> None:
        self.ui_window_elements["parallel_transmission_frame"] = omni_ui.CollapsableFrame(
            title="Parallel Transmission",
            width=omni_ui.Fraction(1),
            height=0,
            collapsed=False,
            style=ui_utils.get_style(),
            horizontal_scrollbar_policy=omni_ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=omni_ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
        )
        with self.ui_window_elements["parallel_transmission_frame"]:
            with omni_ui.VStack(spacing=5, height=0):
                asset_actuator = self._selected_asset_actuator()
                if asset_actuator is None:
                    omni_ui.Label(
                        "No parallel-transmission actuator is active.",
                        tooltip="The UI expects an articulation named 'robot' with a 'parallel_transmission' actuator.",
                    )
                    return

                _, actuator = asset_actuator
                term = self._selected_action_term()
                self._target_prefix = (
                    "Linear Length" if hasattr(actuator, "compute_linear_kinematics") else "Motor Angle"
                )

                if term is not None:
                    term_name = self._parallel_action_terms[self._selected_term_index][0]
                    omni_ui.Label(
                        f"Action Term: {term_name}",
                        tooltip=(
                            "Manager action term that writes actuator-space targets into the controlled output joints."
                        ),
                    )
                else:
                    omni_ui.Label(
                        "Control: IK Joint Targets",
                        tooltip=(
                            "This config drives the output joints through IK-generated joint position targets. "
                            "The actuator converts those joint targets into linear lengths or motor angles."
                        ),
                    )
                with omni_ui.HStack(spacing=4):
                    omni_ui.Label(
                        "Env Index",
                        width=ui_utils.LABEL_WIDTH,
                        tooltip="Environment instance controlled by the manual UI target.",
                    )
                    env_drag = omni_ui.IntDrag(
                        min=0,
                        max=max(self.env.num_envs - 1, 0),
                        step=1,
                        alignment=omni_ui.Alignment.CENTER,
                        tooltip="Select which cloned environment receives manual actuator-space commands.",
                    )
                    env_drag.model.set_value(0)
                    env_drag.model.add_value_changed_fn(self._on_env_index_changed)

                if term is not None:
                    for axis in range(2):
                        self._target_models.append(self._build_target_row(axis))

                    with omni_ui.HStack(spacing=4):
                        omni_ui.Label(
                            "Control",
                            width=ui_utils.LABEL_WIDTH,
                            tooltip=(
                                "Released mirrors the current action command. Hold enables manual UI override for "
                                "the selected environment."
                            ),
                        )
                        self._control_state_label = omni_ui.Label(
                            "Released",
                            tooltip=(
                                "Shows whether the selected environment is controlled by teleop/action input "
                                "or by the UI."
                            ),
                        )

                    with omni_ui.HStack(spacing=4):
                        omni_ui.Button(
                            "Hold UI Target",
                            width=ui_utils.BUTTON_WIDTH,
                            clicked_fn=self._hold_selected_target,
                            tooltip="Enable manual override for the selected environment using the two values above.",
                            style=ui_utils.get_style(),
                        )
                        omni_ui.Button(
                            "Release",
                            width=ui_utils.BUTTON_WIDTH,
                            clicked_fn=self._release_selected_target,
                            tooltip="Release the selected environment back to the action stream.",
                            style=ui_utils.get_style(),
                        )
                else:
                    omni_ui.Label(
                        "Actuator targets are telemetry-only in IK mode.",
                        tooltip=(
                            "Use the SE(3) teleop controls for IK. Linear lengths or motor angles are calculated "
                            "by the actuator."
                        ),
                    )

                omni_ui.Line(width=omni_ui.Fraction(1), style={"color": 0x338A8777})
                self._build_readout(
                    "Current Joint Pos",
                    "Current model-coordinate output-joint positions in configured [pitch, roll] order.",
                )
                self._build_readout(
                    "Current Joint Vel",
                    "Current model-coordinate output-joint velocities in configured [pitch, roll] order.",
                )
                self._build_readout(
                    "Current Act Pos",
                    "Current calculated actuator-space positions. Linear actuators show lengths; "
                    "rotary actuators show motor angles.",
                )
                self._build_readout("Current Act Vel", "Current calculated actuator-space velocities.")
                self._build_readout("Display", "Values emitted for optional visual-only display joints.")
                self._build_readout("Jacobian Det", "Determinant of the actuator-to-output transmission Jacobian.")
                self._build_readout("Jacobian Cond", "Condition number of the transmission Jacobian.")
                self._build_readout("Limit Margin", "Signed distance to configured pitch and roll limits.")
                self._build_readout(
                    "Singular", "True when determinant or condition-number thresholds mark a singularity."
                )
                omni_ui.Line(width=omni_ui.Fraction(1), style={"color": 0x338A8777})
                self._build_readout(
                    "Command Mode",
                    "Latest actuator command mode that produced the effort-chain telemetry.",
                )
                self._build_readout(
                    "Cmd Joint Pos",
                    "Effective output-joint position command after joint order, sign, offset, and output limits.",
                )
                self._build_readout(
                    "Cmd Joint Vel",
                    "Effective output-joint velocity command used by output-joint PD, if provided.",
                )
                self._build_readout(
                    "Pos Joint Effort",
                    "Output-joint effort contribution from output-joint position error.",
                )
                self._build_readout(
                    "Vel Joint Effort",
                    "Output-joint effort contribution from output-joint velocity error.",
                )
                self._build_readout(
                    "FF Joint Effort",
                    "Output-joint feedforward effort contribution, if provided.",
                )
                self._build_readout(
                    "Calc Joint Effort",
                    "Output-joint effort calculated or reconstructed by the joint-position command path "
                    "before output torque clipping.",
                )
                self._build_readout(
                    "Converted Act Effort",
                    "Actuator-space effort command before force or torque limits; "
                    "for actuator-space PD this is the direct PD output.",
                )
                self._build_readout(
                    "Actuator Output Effort",
                    "Actuator-space effort after linear force or rotary motor torque limits.",
                )
                self._build_readout(
                    "Out Joint Effort",
                    "Output-joint effort reconstructed from the limited actuator-space effort.",
                )
                self._build_readout(
                    "Applied Joint Effort",
                    "Final output-joint effort after the actuator output torque limit.",
                )

    def _build_target_row(self, axis: int):
        with omni_ui.HStack(spacing=4):
            omni_ui.Label(
                f"{self._target_prefix} {axis + 1}",
                width=ui_utils.LABEL_WIDTH,
                tooltip=(
                    "Manual actuator-space target. Linear actuators use length in meters; rotary crank actuators "
                    "use motor angle in radians."
                ),
            )
            drag = omni_ui.FloatDrag(
                alignment=omni_ui.Alignment.CENTER,
                tooltip=(
                    "Shows the current command while released. Press Hold UI Target before dragging or typing a "
                    "manual command."
                ),
            )
            drag.model.set_value(self._default_target_value(axis))
            drag.model.add_value_changed_fn(lambda model, axis=axis: self._on_target_changed(axis, model))
            return drag.model

    def _build_readout(self, name: str, tooltip: str) -> None:
        with omni_ui.HStack(spacing=4):
            omni_ui.Label(
                name,
                width=190,
                tooltip=tooltip,
            )
            label = omni_ui.Label("-", tooltip=tooltip)
            self._readout_labels[name] = label

    def _default_target_value(self, axis: int) -> float:
        term = self._selected_action_term()
        if term is None:
            return 0.0
        return float(term.processed_actions[self._selected_env_index, axis].detach().cpu())

    def _on_env_index_changed(self, model) -> None:
        self._selected_env_index = min(max(int(model.as_int), 0), self.env.num_envs - 1)
        if model.as_int != self._selected_env_index:
            model.set_value(self._selected_env_index)
        self._set_target_models_from_selected_env()
        self._update_parallel_transmission_readouts(force=True)

    def _on_target_changed(self, axis: int, model) -> None:
        if self._updating_targets:
            return
        term = self._selected_action_term()
        if term is None:
            return
        if not self._is_selected_env_manual_control_enabled(term):
            self._set_target_models_from_selected_env()
            return
        command = self._target_values()
        command[axis] = float(model.as_float)
        term.set_manual_command(command, env_ids=self._selected_env_ids(term))

    def _hold_selected_target(self) -> None:
        term = self._selected_action_term()
        if term is None:
            return
        term.set_manual_command(self._target_values(), env_ids=self._selected_env_ids(term))
        self._update_control_state_label(term)

    def _release_selected_target(self) -> None:
        term = self._selected_action_term()
        if term is None:
            return
        term.clear_manual_command(env_ids=self._selected_env_ids(term))
        self._set_target_models_from_selected_env()
        self._update_control_state_label(term)

    def _target_values(self) -> torch.Tensor:
        values = [float(model.as_float) for model in self._target_models]
        term = self._selected_action_term()
        device = "cpu" if term is None else term.processed_actions.device
        return torch.tensor(values, dtype=torch.float32, device=device)

    def _set_target_models_from_selected_env(self) -> None:
        term = self._selected_action_term()
        if term is None or len(self._target_models) != 2:
            return
        env_index = min(max(self._selected_env_index, 0), self.env.num_envs - 1)
        values = term.processed_actions[env_index].detach().cpu()
        self._updating_targets = True
        for axis, model in enumerate(self._target_models):
            model.set_value(float(values[axis]))
        self._updating_targets = False
        self._update_control_state_label(term)

    def _is_selected_env_manual_control_enabled(self, term: ParallelTransmissionActuatorPositionAction) -> bool:
        env_index = min(max(self._selected_env_index, 0), self.env.num_envs - 1)
        return bool(term.manual_command_enabled[env_index].item())

    def _update_control_state_label(self, term: ParallelTransmissionActuatorPositionAction | None = None) -> None:
        if self._control_state_label is None:
            return
        term = self._selected_action_term() if term is None else term
        if term is None:
            self._control_state_label.text = "-"
            return
        self._control_state_label.text = "UI Hold" if self._is_selected_env_manual_control_enabled(term) else "Released"

    def _update_parallel_transmission_readouts(self, _event=None, *, force: bool = False) -> None:
        if not force and self._transmission_window is not None and not self._transmission_window.visible:
            return
        asset_actuator = self._selected_asset_actuator()
        if asset_actuator is None or len(self._readout_labels) == 0:
            return

        now = time.monotonic()
        if not force and now - self._last_readout_update_time < self._readout_update_period:
            return
        self._last_readout_update_time = now

        asset, actuator = asset_actuator
        env_index = min(max(self._selected_env_index, 0), self.env.num_envs - 1)

        joint_pos_group = asset.data.joint_pos[env_index, actuator.joint_indices].unsqueeze(0)
        joint_vel_group = asset.data.joint_vel[env_index, actuator.joint_indices].unsqueeze(0)
        joint_pos = actuator._to_model_position(joint_pos_group)[0]
        joint_vel = actuator._to_model_velocity(joint_vel_group)[0]
        actuator_position = actuator.actuator_positions[env_index]
        actuator_velocity = actuator.actuator_velocities[env_index]
        _, display_position, display_velocity = actuator.get_display_joint_state()
        display_state = torch.cat((display_position[env_index], display_velocity[env_index]), dim=0)

        self._readout_labels["Current Joint Pos"].text = self._format_vector(joint_pos)
        self._readout_labels["Current Joint Vel"].text = self._format_vector(joint_vel)
        self._readout_labels["Current Act Pos"].text = self._format_vector(actuator_position)
        self._readout_labels["Current Act Vel"].text = self._format_vector(actuator_velocity)
        self._readout_labels["Display"].text = self._format_vector(display_state)
        self._readout_labels["Jacobian Det"].text = self._format_scalar(actuator.jacobian_det[env_index])
        self._readout_labels["Jacobian Cond"].text = self._format_scalar(actuator.jacobian_cond[env_index])
        self._readout_labels["Limit Margin"].text = self._format_vector(actuator.position_limit_margin[env_index])
        self._readout_labels["Singular"].text = str(
            bool(actuator.jacobian_is_singular[env_index].detach().cpu().item())
        )
        self._update_effort_chain_readouts(actuator, env_index)

        term = self._selected_action_term()
        if term is not None:
            if not self._is_selected_env_manual_control_enabled(term):
                self._set_target_models_from_selected_env()
            else:
                self._update_control_state_label(term)

    def _update_effort_chain_readouts(self, actuator, env_index: int) -> None:
        effort_labels = (
            "Command Mode",
            "Cmd Joint Pos",
            "Cmd Joint Vel",
            "Pos Joint Effort",
            "Vel Joint Effort",
            "FF Joint Effort",
            "Calc Joint Effort",
            "Converted Act Effort",
            "Actuator Output Effort",
            "Out Joint Effort",
            "Applied Joint Effort",
        )
        chain = getattr(actuator, "joint_position_effort_chain", None)
        if chain is None:
            for label_name in effort_labels:
                self._readout_labels[label_name].text = "-"
            return

        self._readout_labels["Command Mode"].text = chain.command_mode
        self._readout_labels["Cmd Joint Pos"].text = self._format_vector(chain.command_joint_position[env_index])
        self._readout_labels["Cmd Joint Vel"].text = self._format_optional_vector(
            chain.command_joint_velocity, env_index
        )
        self._readout_labels["Pos Joint Effort"].text = self._format_optional_vector(
            chain.position_joint_effort, env_index
        )
        self._readout_labels["Vel Joint Effort"].text = self._format_optional_vector(
            chain.velocity_joint_effort, env_index
        )
        self._readout_labels["FF Joint Effort"].text = self._format_optional_vector(
            chain.feedforward_joint_effort, env_index
        )
        self._readout_labels["Calc Joint Effort"].text = self._format_vector(chain.calculated_joint_effort[env_index])
        self._readout_labels["Converted Act Effort"].text = self._format_vector(
            chain.converted_actuator_effort[env_index]
        )
        self._readout_labels["Actuator Output Effort"].text = self._format_vector(
            chain.actuator_output_effort[env_index]
        )
        self._readout_labels["Out Joint Effort"].text = self._format_vector(chain.out_joint_effort[env_index])
        self._readout_labels["Applied Joint Effort"].text = self._format_vector(chain.applied_joint_effort[env_index])

    @staticmethod
    def _format_number(number: float) -> str:
        if math.isinf(number):
            return "inf"
        if math.isnan(number):
            return "nan"
        return f"{number:.6g}"

    @classmethod
    def _format_scalar(cls, value: torch.Tensor | float) -> str:
        number = float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)
        return cls._format_number(number)

    @classmethod
    def _format_vector(cls, value: torch.Tensor) -> str:
        values = value.detach().cpu().reshape(-1).tolist()
        return "[" + ", ".join(cls._format_number(float(item)) for item in values) + "]"

    @classmethod
    def _format_optional_vector(cls, value: torch.Tensor | None, env_index: int) -> str:
        if value is None:
            return "-"
        return cls._format_vector(value[env_index])
