# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os
import pprint
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import carb
import omni.ext

from .generator import ParallelTransmissionUsdCfgGenerator

if TYPE_CHECKING:
    import omni.ui as ui
else:
    ui = None


_WINDOW_TITLE = "Parallel Transmission CFG"
_THREE_BAR_MODE = "linear_three_bar"
_FOUR_BAR_MODE = "linear_four_bar"
_LINEAR_MODE = "linear"
_ROTARY_MODE = "rotary"
_LINEAR_LINKAGE_MODES = (_THREE_BAR_MODE, _FOUR_BAR_MODE)
_ACTUATOR_MODES = (*_LINEAR_LINKAGE_MODES, _LINEAR_MODE, _ROTARY_MODE)
_ACTUATOR_MODE_LABELS = (
    "Type 1A - 3-Bar Bell Crank",
    "Type 1B - 4-Bar Linkage",
    "Type 2 - Dual Linear",
    "Type 3 - Dual Rotary",
)
_DEFAULT_JOINT_ORDER = ("pitch", "roll")
_JOINT_LIMIT_SOURCES = ("usd", "custom")
_OUTPUT_LIMIT_PREFIXES = ("linkage_output", "pitch", "roll")
_LINEAR_LINKAGE_COMMAND_MODES = (
    "linear_position",
    "linear_effort",
    "joint_position",
    "output_joint_position",
    "joint_effort",
)
_LINEAR_COMMAND_MODES = (
    "linear_position",
    "stretch_diff",
    "joint_position",
    "output_joint_position",
    "joint_effort",
)
_ROTARY_COMMAND_MODES = (
    "motor_position",
    "joint_position",
    "output_joint_position",
    "motor_effort",
    "joint_effort",
)
_COMMAND_MODE_LABELS = {
    "linear_position": "Linear position (m)",
    "linear_effort": "Linear force (N)",
    "stretch_diff": "Stretch / differential (m)",
    "joint_position": "Model output position via actuator PD (rad)",
    "output_joint_position": "Model output position via joint PD (rad)",
    "joint_effort": "Output torque (N*m)",
    "motor_position": "Motor position (rad)",
    "motor_effort": "Motor torque (N*m)",
}
_DISPLAY_SCALAR_JOINT_TYPES = ("prismatic", "revolute")
_DISPLAY_SCALAR_SOURCES = ("actuator_position", "linear_length", "motor_position")
_LINEAR_LINKAGE_ROD_SOURCES = {"a": "linear_rod_pose", "p": "input_rocker_pose", "c": "coupler_rod_pose"}
_JOINT_PATH_NAME_FIELDS = {
    "linkage_output_joint_prim_path": ("linkage_output_joint_name", "output_joint"),
    "pitch_joint_prim_path": ("pitch_output_joint_name", "ankle_pitch_joint"),
    "roll_joint_prim_path": ("roll_output_joint_name", "ankle_roll_joint"),
    "linkage_display_joint_prim_path": ("linkage_display_joint_name", ""),
    **{
        f"linkage_display_{point}_joint_prim_path": (f"linkage_display_{point}_joint_name", "")
        for point in ("a", "p", "c")
    },
    **{f"display_scalar_joint_{index}_prim_path": (f"display_scalar_joint_{index}_name", "") for index in (5, 6)},
}

_FIELD_TOOLTIPS = {
    "linkage_transmission_root_link": "Name of the fixed link containing the Type 1 geometry frame.",
    "linkage_root_link_prim_path": "USD prim path of the fixed Type 1 transmission root link.",
    "linkage_output_link_name": "Name of the link rotated by the physical output revolute joint.",
    "linkage_output_link_prim_path": "USD prim path of the Type 1 output link.",
    "linkage_output_joint_prim_path": "Single physical revolute joint between the Type 1 root and output links.",
    "linkage_output_joint_name": "Isaac Lab name of the physical output revolute joint.",
    "linkage_joint_sign": (
        "Coordinate sign in q_model = sign * q_isaac + offset. Keep the USD joint axis physical; use this sign "
        "instead of flipping the axis to make mirrored mechanisms look alike."
    ),
    "linkage_joint_position_offset": "Model-coordinate offset in q_model = sign * q_isaac + offset.",
    "linkage_actuator_mount_xform": "Fixed prismatic-actuator mounting marker, resolved in the root frame.",
    "linkage_input_pivot_xform": "Fixed four-bar input-rocker pivot marker, resolved in the root frame.",
    "linkage_output_pivot_xform": "Fixed output-joint pivot marker; it must lie on the parsed revolute axis.",
    "linkage_driven_pin_home_xform": "Driven pin marker at physical output-joint position zero.",
    "linkage_output_pin_home_xform": "Output pin marker at physical output-joint position zero.",
    "linkage_zero_length": "Measure the physical zero-pose distance from actuator mount to driven pin.",
    "linkage_output_limit_min": "Lower model limit in radians. Automatic from USD unless Custom is selected.",
    "linkage_output_limit_max": "Upper model limit in radians. Automatic from USD unless Custom is selected.",
    "linkage_length_limit_min": "Optional lower virtual prismatic length limit.",
    "linkage_length_limit_max": "Optional upper virtual prismatic length limit.",
    "linkage_output_torque_limit": "Optional physical output-joint torque limit.",
    "linkage_linear_velocity_limit": "Optional virtual prismatic speed limit.",
    "linkage_force_limit": "Optional virtual prismatic axial-force limit.",
    "linkage_linear_stiffness": "Optional prismatic length-space position gain.",
    "linkage_linear_damping": "Optional prismatic length-rate gain.",
    "linkage_output_joint_stiffness": "Optional output-joint position gain for output_joint_position mode.",
    "linkage_output_joint_damping": "Optional output-joint velocity gain for output_joint_position mode.",
    "linkage_inverse_damping": "Damping coefficient used by the scalar inverse transmission solve.",
    "linkage_constraint_denominator_min": "Four-bar closure denominator threshold used near toggle positions.",
    "linkage_jacobian_abs_min": "Optional full-model diagnostic threshold for absolute scalar leverage.",
    "linkage_display_joint_name": "Optional scalar display DOF driven by the virtual prismatic length.",
    "linkage_display_joint_prim_path": "Optional USD prim path retained for the Type 1 scalar display joint.",
    "linkage_display_joint_scale": "Prismatic: USD-derived direction sign. Revolute: manual length-to-angle scale.",
    "linkage_display_joint_offset": "Prismatic: USD-derived reference offset in m. Revolute: manual offset in rad.",
    "transmission_root_link": "Name of the upstream link used as the local transmission frame.",
    "root_link_prim_path": "USD prim path of the upstream transmission root link. Select the prim and press Sel.",
    "foot_link_name": "Name of the downstream foot link carrying the moving foot-side anchors.",
    "foot_link_prim_path": "USD prim path of the downstream foot link. Select the prim and press Sel.",
    "pitch_joint_prim_path": "USD revolute joint prim that represents pitch in model coordinates.",
    "roll_joint_prim_path": "USD revolute joint prim that represents roll in model coordinates.",
    "pitch_output_joint_name": "Isaac Lab output joint name for model pitch. Leave paired with roll.",
    "roll_output_joint_name": "Isaac Lab output joint name for model roll. Leave paired with pitch.",
    "joint_sign": (
        "Two comma-separated signs in model order [pitch, roll], used in "
        "q_model = joint_sign * q_isaac + joint_position_offset."
    ),
    "joint_position_offset": "Two comma-separated model-coordinate offsets in [pitch, roll] order, in radians.",
    "pitch_limit_min": "Model-coordinate pitch lower limit in radians. Automatic from USD or an explicit custom range.",
    "pitch_limit_max": "Model-coordinate pitch upper limit in radians. Automatic from USD or an explicit custom range.",
    "roll_limit_min": "Model-coordinate roll lower limit in radians. Automatic from USD or an explicit custom range.",
    "roll_limit_max": "Model-coordinate roll upper limit in radians. Automatic from USD or an explicit custom range.",
    "jacobian_det_min": "Optional singularity threshold on abs(det(J)). Blank keeps actuator cfg default.",
    "jacobian_cond_max": "Optional singularity threshold on cond(J). Blank keeps actuator cfg default.",
    "display_scalar_joint_5_name": "Optional scalar display joint name for actuator 5.",
    "display_scalar_joint_6_name": "Optional scalar display joint name for actuator 6.",
    "display_scalar_joint_5_prim_path": "Optional USD prim path of the scalar display joint for actuator 5.",
    "display_scalar_joint_6_prim_path": "Optional USD prim path of the scalar display joint for actuator 6.",
    "display_pair_joint_5_names": "Two comma-separated display DOF names for the 2D revolute rod target of actuator 5.",
    "display_pair_joint_6_names": "Two comma-separated display DOF names for the 2D revolute rod target of actuator 6.",
    "display_pair_joint_5_0_prim_path": (
        "First revolute display joint prim for actuator 5 rod orientation. Order parent to child; the actual "
        "parent endpoint and mirrored sign are resolved from body0/body1 topology."
    ),
    "display_pair_joint_5_1_prim_path": (
        "Second revolute display joint prim for actuator 5 rod orientation. Order parent to child; the actual "
        "parent endpoint and mirrored sign are resolved from body0/body1 topology."
    ),
    "display_pair_joint_6_0_prim_path": (
        "First revolute display joint prim for actuator 6 rod orientation. Order parent to child; the actual "
        "parent endpoint and mirrored sign are resolved from body0/body1 topology."
    ),
    "display_pair_joint_6_1_prim_path": (
        "Second revolute display joint prim for actuator 6 rod orientation. Order parent to child; the actual "
        "parent endpoint and mirrored sign are resolved from body0/body1 topology."
    ),
    "display_scalar_joint_5_type": "Select prismatic or revolute scalar display output for actuator 5.",
    "display_scalar_joint_6_type": "Select prismatic or revolute scalar display output for actuator 6.",
    "display_scalar_joint_5_source": "Select the scalar actuator quantity used by actuator 5 display target.",
    "display_scalar_joint_6_source": "Select the scalar actuator quantity used by actuator 6 display target.",
    "display_pair_joint_5_source": (
        "2D revolute rod target source for actuator 5; derived from the selected actuator type."
    ),
    "display_pair_joint_6_source": (
        "2D revolute rod target source for actuator 6; derived from the selected actuator type."
    ),
    "display_scalar_joint_scale_5": "Type 2 prismatic: USD-derived direction sign. Other scalar mappings are manual.",
    "display_scalar_joint_scale_6": "Type 2 prismatic: USD-derived direction sign. Other scalar mappings are manual.",
    "display_scalar_joint_offset_5": (
        "Type 2 prismatic: USD-derived offset in m. Other scalar offsets are manual (m/rad)."
    ),
    "display_scalar_joint_offset_6": (
        "Type 2 prismatic: USD-derived offset in m. Other scalar offsets are manual (m/rad)."
    ),
    "display_pair_joint_scale_5": "Scale applied to actuator 5 2D rod display positions.",
    "display_pair_joint_scale_6": "Scale applied to actuator 6 2D rod display positions.",
    "display_pair_joint_offset_5": "Offset added to actuator 5 2D rod display positions.",
    "display_pair_joint_offset_6": "Offset added to actuator 6 2D rod display positions.",
    "base_anchor_5_xform": "USD Xform marker for linear actuator 5 base-side anchor, fixed to the root link.",
    "base_anchor_6_xform": "USD Xform marker for linear actuator 6 base-side anchor, fixed to the root link.",
    "linear_foot_anchor_5_xform": "USD Xform marker for linear actuator 5 foot-side anchor, fixed to the foot link.",
    "linear_foot_anchor_6_xform": "USD Xform marker for linear actuator 6 foot-side anchor, fixed to the foot link.",
    "linear_zero_lengths": (
        "Compute Type 2 zero-pose actuator lengths from each root-side anchor to the paired foot-side anchor."
    ),
    "rotary_foot_anchor_5_xform": "USD Xform marker for rotary rod 5 foot-side anchor, fixed to the foot link.",
    "rotary_foot_anchor_6_xform": "USD Xform marker for rotary rod 6 foot-side anchor, fixed to the foot link.",
    "motor_center_5_xform": "USD Xform marker for motor 5 center, fixed to the root link.",
    "motor_center_6_xform": "USD Xform marker for motor 6 center, fixed to the root link.",
    "crank_frame_5_xform": "USD Xform marker whose local Y/Z axes define crank plane 5.",
    "crank_frame_6_xform": "USD Xform marker whose local Y/Z axes define crank plane 6.",
    "crank_pin_reference_5_xform": "USD Xform marker for crank pin 5 at the reference pose, used for calibration.",
    "crank_pin_reference_6_xform": "USD Xform marker for crank pin 6 at the reference pose, used for calibration.",
    "virtual_motor_5_name": "Optional name for virtual rotary motor 5 in generated metadata.",
    "virtual_motor_6_name": "Optional name for virtual rotary motor 6 in generated metadata.",
    "output_path": "File path where Save File writes the generated Python cfg snippet.",
}

for _point in _LINEAR_LINKAGE_ROD_SOURCES:
    for _suffix, _tooltip in {
        "joint_name": "Optional visual revolute DOF name. Fill both the name and joint prim to enable this target.",
        "joint_prim_path": (
            "Visual revolute joint prim. Its connected bodies, joint frames and existing linkage markers "
            "determine the axis and zero alignment automatically. Finite authored limits are read from USD."
        ),
        "scale": "Scale from solved parent-relative rod angle to display position, independent of joint_sign.",
        "offset": "Additional offset in display radians after scaling. USD joint-zero alignment is automatic.",
    }.items():
        _FIELD_TOOLTIPS[f"linkage_display_{_point}_{_suffix}"] = _tooltip


class ParallelTransmissionCfgExtension(omni.ext.IExt):
    """Isaac Sim extension UI for generating USD-derived actuator cfg kwargs."""

    def on_startup(self, ext_id: str):
        global ui
        if ui is None:
            import omni.ui as _ui

            ui = _ui
        self._ext_id = ext_id
        self._mode = _LINEAR_MODE
        self._joint_order = list(_DEFAULT_JOINT_ORDER)
        self._joint_limit_source = "usd"
        self._linear_linkage_command_mode = _LINEAR_LINKAGE_COMMAND_MODES[0]
        self._linear_command_mode = _LINEAR_COMMAND_MODES[0]
        self._rotary_command_mode = _ROTARY_COMMAND_MODES[0]
        self._linear_linkage_display_joint_type = "prismatic"
        self._display_scalar_joint_types = {5: "prismatic", 6: "prismatic"}
        self._display_scalar_sources = {
            5: self._default_scalar_display_source(),
            6: self._default_scalar_display_source(),
        }
        self._fields: dict[str, ui.StringField] = {}
        self._generation_warnings: tuple[str, ...] = ()
        self._display_calibration_summary: tuple[str, ...] = ()
        self._updating_derived_fields = False
        self._export_display_drives = False
        self._generated_text = ""
        self._window = ui.Window(_WINDOW_TITLE, width=780, height=900, visible=True)
        self._build_ui()
        self._set_joint_limit_source(self._joint_limit_source)
        self._set_mode(_LINEAR_MODE)
        self._set_joint_order(_DEFAULT_JOINT_ORDER)
        self._set_linear_linkage_command_mode(self._linear_linkage_command_mode)
        self._set_linear_command_mode(self._linear_command_mode)
        self._set_rotary_command_mode(self._rotary_command_mode)
        self._set_linear_linkage_display_joint_type(self._linear_linkage_display_joint_type)
        for actuator_index in (5, 6):
            self._set_display_scalar_joint_type(actuator_index, self._display_scalar_joint_types[actuator_index])
            self._set_display_scalar_source(actuator_index, self._display_scalar_sources[actuator_index])
        self._set_display_pair_source_labels()
        self._set_status("Ready. Fill paths manually or use Sel buttons from the current USD selection.")
        carb.log_info(f"[{_WINDOW_TITLE}] startup")

    def on_shutdown(self):
        if getattr(self, "_window", None) is not None:
            self._window.visible = False
            self._window.destroy()
            self._window = None
        self._fields = {}
        self._generation_warnings = ()
        self._generated_text = ""
        carb.log_info(f"[{_WINDOW_TITLE}] shutdown")

    def _build_ui(self):
        with self._window.frame:
            with ui.VStack(spacing=8, width=ui.Fraction(1), height=ui.Fraction(1)):
                self._build_header()
                self._form_scroll = ui.ScrollingFrame(
                    width=ui.Fraction(1),
                    height=ui.Fraction(1),
                    horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                    vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                )
                with self._form_scroll:
                    with ui.VStack(spacing=8, width=ui.Fraction(1), height=0):
                        self._build_linear_linkage_stage_frame()
                        self._build_stage_frame()
                        self._build_linear_linkage_frame()
                        self._build_linear_frame()
                        self._build_rotary_frame()
                        self._build_calibration_frame()
                        self._build_control_frame()
                        self._build_linear_linkage_display_frame()
                        self._build_display_frame()
                        self._build_display_drive_frame()
                        self._build_numerical_frame()
                        self._build_output_frame()
                self._build_footer()

    def _build_header(self):
        with ui.HStack(height=32, spacing=6):
            ui.Label("Actuator type", width=190, tooltip="Select the transmission model to generate.")
            self._mode_selector = ui.ComboBox(
                _ACTUATOR_MODES.index(self._mode), *_ACTUATOR_MODE_LABELS, width=ui.Fraction(1)
            )
            self._mode_selector.model.add_item_changed_fn(
                lambda model, _item: self._set_mode(_ACTUATOR_MODES[model.get_item_value_model().as_int])
            )
        self._zero_pose_label = ui.Label(
            "Before measuring or exporting: place the physical Isaac output joint(s) at 0 rad and align visual rods "
            "to the home markers. Model sign/offset do not change this USD pose. Geometry uses m; angles use rad.",
            word_wrap=True,
            height=0,
        )

    def _build_control_frame(self):
        with ui.CollapsableFrame(title="Control and Limits", collapsed=False, height=0):
            with ui.VStack(spacing=5, height=0):
                self._linear_linkage_command_row = self._add_command_mode_selector(
                    modes=_LINEAR_LINKAGE_COMMAND_MODES,
                    selected_fn=self._set_linear_linkage_command_mode,
                    selector_attr="_linear_linkage_command_mode_selector",
                )
                self._linear_command_row = self._add_command_mode_selector(
                    modes=_LINEAR_COMMAND_MODES,
                    selected_fn=self._set_linear_command_mode,
                    selector_attr="_linear_command_mode_selector",
                )
                self._rotary_command_row = self._add_command_mode_selector(
                    modes=_ROTARY_COMMAND_MODES,
                    selected_fn=self._set_rotary_command_mode,
                    selector_attr="_rotary_command_mode_selector",
                )
                with ui.HStack(height=28, spacing=6):
                    ui.Label("Output limit source", width=190)
                    self._joint_limit_source_selector = ui.ComboBox(
                        0, "USD (automatic)", "Custom working range", width=ui.Fraction(1)
                    )
                    self._joint_limit_source_selector.model.add_item_changed_fn(
                        lambda model, _item: self._set_joint_limit_source(
                            _JOINT_LIMIT_SOURCES[model.get_item_value_model().as_int]
                        )
                    )
                self._joint_limit_source_label = ui.Label("", word_wrap=True, height=0)
                self._build_linear_linkage_limits_frame()
                self._build_limits_frame()

    def _build_calibration_frame(self):
        with ui.CollapsableFrame(title="Derived Calibration (read-only)", collapsed=False, height=0):
            self._calibration_summary_label = ui.Label("", word_wrap=True, height=0)

    def _build_numerical_frame(self):
        self._numerical_frame = ui.CollapsableFrame(title="Numerical Safeguards (advanced)", collapsed=True, height=0)
        with self._numerical_frame:
            with ui.VStack(spacing=5, height=0):
                self._linear_linkage_numerical_controls = ui.VStack(spacing=5, height=0)
                with self._linear_linkage_numerical_controls:
                    self._add_text_field("Inverse damping", "linkage_inverse_damping", default_value="0.0001")
                    self._add_text_field(
                        "Closure denom min (4-Bar)", "linkage_constraint_denominator_min", default_value="0.000001"
                    )
                    self._add_text_field("Jacobian abs min", "linkage_jacobian_abs_min")
                    ui.Label(
                        "Inverse damping regularizes torque-to-force conversion; it is not physical damping. "
                        "Closure protection applies only to 4-Bar. Jacobian abs min is diagnostic only.",
                        word_wrap=True,
                        height=0,
                    )
                self._parallel_numerical_controls = ui.VStack(spacing=5, height=0)
                with self._parallel_numerical_controls:
                    self._add_text_field("Jacobian det min", "jacobian_det_min")
                    self._add_text_field("Jacobian cond max", "jacobian_cond_max")

    def _build_linear_linkage_stage_frame(self):
        self._linear_linkage_stage_frame = ui.CollapsableFrame(
            title="Type 1 Stage, Root, and Output Joint",
            collapsed=False,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._linear_linkage_stage_frame:
            with ui.VStack(spacing=5, height=0):
                self._add_text_field("Root link name", "linkage_transmission_root_link", default_value="linkage_root")
                self._add_path_field("Root link prim", "linkage_root_link_prim_path")
                self._add_text_field("Output link name", "linkage_output_link_name", default_value="output_link")
                self._add_path_field("Output link prim", "linkage_output_link_prim_path")
                with ui.HStack(height=28, spacing=6):
                    ui.Label("", width=190)
                    ui.Button(
                        "Auto Joint",
                        width=110,
                        tooltip="Find the single revolute joint directly connecting the root and output links.",
                        clicked_fn=self._on_auto_output_joint,
                    )
                    ui.Label(
                        "Finds one root-to-output revolute joint.",
                        width=ui.Fraction(1),
                        tooltip="Set both Type 1 link prim paths before discovery.",
                    )
                self._add_path_field("Output joint prim", "linkage_output_joint_prim_path")
                self._add_text_field("Output joint name", "linkage_output_joint_name", default_value="output_joint")
                self._add_text_field("Joint sign", "linkage_joint_sign", default_value="1.0")
                self._add_text_field("Model offset (rad)", "linkage_joint_position_offset", default_value="0.0")

    def _build_stage_frame(self):
        self._stage_frame = ui.CollapsableFrame(
            title="Stage, Links, and Pitch/Roll Chain",
            collapsed=False,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._stage_frame:
            with ui.VStack(spacing=5, height=0):
                self._add_text_field("Root link name", "transmission_root_link", default_value="ankle_parent")
                self._add_path_field("Root link prim", "root_link_prim_path")
                self._add_text_field("Foot link name", "foot_link_name", default_value="foot")
                self._add_path_field("Foot link prim", "foot_link_prim_path")
                self._add_joint_order_selector()
                with ui.HStack(height=28, spacing=6):
                    ui.Label("", width=190)
                    ui.Button(
                        "Auto Chain",
                        width=110,
                        tooltip=(
                            "Find the two revolute joints between the root and foot prims, "
                            "then assign them using the selected order."
                        ),
                        clicked_fn=self._on_auto_chain,
                    )
                    ui.Label(
                        "Finds the two revolute joints between root and foot.",
                        width=ui.Fraction(1),
                        tooltip=(
                            "Set root/foot prim paths first. The selected joint order controls pitch/roll assignment."
                        ),
                    )
                self._add_path_field("Pitch joint prim", "pitch_joint_prim_path")
                self._add_path_field("Roll joint prim", "roll_joint_prim_path")
                self._add_text_field("Pitch output joint", "pitch_output_joint_name", default_value="ankle_pitch_joint")
                self._add_text_field("Roll output joint", "roll_output_joint_name", default_value="ankle_roll_joint")
                self._add_text_field("Joint signs [pitch, roll]", "joint_sign", default_value="1.0, 1.0")
                self._add_text_field("Offsets [pitch, roll] (rad)", "joint_position_offset", default_value="0.0, 0.0")

    def _build_linear_linkage_limits_frame(self):
        self._linear_linkage_limits_frame = ui.CollapsableFrame(
            title="Type 1 Gains and Limits",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._linear_linkage_limits_frame:
            with ui.VStack(spacing=5, height=0):
                with ui.HStack(height=28, spacing=6):
                    ui.Label("", width=190)
                    ui.Button(
                        "Load USD Limit",
                        width=130,
                        tooltip=(
                            "Read the selected output revolute joint's finite authored limits, convert degrees "
                            "to radians, then map them into the configured model coordinate."
                        ),
                        clicked_fn=self._on_load_linear_linkage_usd_limit,
                    )
                    ui.Label(
                        "Copies USD hard limits into the model working range.",
                        width=ui.Fraction(1),
                        tooltip=(
                            "Automatic mode refreshes this range on Generate/Save. "
                            "Custom ranges stay within USD bounds."
                        ),
                    )
                self._add_optional_range_fields(
                    "Model output limits (rad)", "linkage_output_limit_min", "linkage_output_limit_max"
                )
                self._add_optional_range_fields(
                    "Length limits (m)", "linkage_length_limit_min", "linkage_length_limit_max"
                )
                self._add_text_field("Output torque limit (N*m)", "linkage_output_torque_limit")
                self._add_text_field("Linear speed limit (m/s)", "linkage_linear_velocity_limit")
                self._add_text_field("Axial force limit (N)", "linkage_force_limit")
                self._add_text_field("Length Kp (N/m)", "linkage_linear_stiffness")
                self._add_text_field("Length Kd (N*s/m)", "linkage_linear_damping")
                self._add_text_field("Output Kp (N*m/rad)", "linkage_output_joint_stiffness")
                self._add_text_field("Output Kd (N*m*s/rad)", "linkage_output_joint_damping")

    def _build_limits_frame(self):
        self._limits_frame = ui.CollapsableFrame(
            title="Model Joint Limits",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._limits_frame:
            with ui.VStack(spacing=5, height=0):
                with ui.HStack(height=28, spacing=6):
                    ui.Label("", width=190)
                    ui.Button(
                        "Load USD Limits",
                        width=130,
                        tooltip=(
                            "Read finite authored pitch/roll revolute limits, convert degrees to radians, then "
                            "map them into model coordinates using the configured signs and offsets."
                        ),
                        clicked_fn=self._on_load_pitch_roll_usd_limits,
                    )
                    ui.Label(
                        "Copies both USD hard limits into model working ranges.",
                        width=ui.Fraction(1),
                        tooltip=(
                            "Automatic mode refreshes both ranges on Generate/Save. "
                            "Custom ranges stay within USD bounds."
                        ),
                    )
                with ui.HStack(height=24, spacing=6):
                    ui.Label("Model pitch limits (rad)", width=190, tooltip="Model-coordinate pitch range in radians.")
                    ui.Label("min", width=30, tooltip=self._field_tooltip("pitch_limit_min"))
                    self._add_inline_text_field("pitch_limit_min")
                    ui.Label("max", width=30, tooltip=self._field_tooltip("pitch_limit_max"))
                    self._add_inline_text_field("pitch_limit_max")
                with ui.HStack(height=24, spacing=6):
                    ui.Label("Model roll limits (rad)", width=190, tooltip="Model-coordinate roll range in radians.")
                    ui.Label("min", width=30, tooltip=self._field_tooltip("roll_limit_min"))
                    self._add_inline_text_field("roll_limit_min")
                    ui.Label("max", width=30, tooltip=self._field_tooltip("roll_limit_max"))
                    self._add_inline_text_field("roll_limit_max")

    def _build_linear_linkage_display_frame(self):
        self._linear_linkage_display_frame = ui.CollapsableFrame(
            title="Optional Type 1 Display Targets",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._linear_linkage_display_frame:
            with ui.VStack(spacing=5, height=0):
                ui.Label("Scalar length display (optional)", height=24)
                self._add_linear_linkage_display_type_selector()
                self._add_text_field("DOF name", "linkage_display_joint_name")
                self._add_path_field("Joint prim", "linkage_display_joint_prim_path")
                self._add_text_field("Scale", "linkage_display_joint_scale", default_value="1.0")
                self._add_text_field("Offset (m or rad)", "linkage_display_joint_offset", default_value="0.0")
                ui.Label(
                    "Prismatic: select a joint prim. Scale/offset are derived from USD on every Generate/Save; "
                    "Calibrate from USD measures them without exporting. Revolute scalar mappings remain manual.",
                    word_wrap=True,
                    height=0,
                )
                self._linkage_rod_frames = {}
                for point, title in (
                    ("a", "A: actuator rod A -> B"),
                    ("p", "P: input rocker P -> B"),
                    ("c", "C: coupler C -> B (relative to output)"),
                ):
                    frame = ui.CollapsableFrame(title=title, collapsed=True, height=0)
                    self._linkage_rod_frames[point] = frame
                    with frame:
                        with ui.VStack(spacing=5, height=0):
                            prefix = f"linkage_display_{point}_"
                            self._add_text_field("Revolute DOF name", prefix + "joint_name")
                            self._add_path_field("Revolute joint prim", prefix + "joint_prim_path")
                            self._add_text_field("Scale", prefix + "scale", default_value="1.0")
                            self._add_text_field("Offset (rad)", prefix + "offset", default_value="0.0")

    def _build_display_frame(self):
        self._display_frame = ui.CollapsableFrame(
            title="Optional Visual Display Targets",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._display_frame:
            with ui.VStack(spacing=5, height=0):
                self._add_display_target_controls(5)
                self._add_display_target_controls(6)

    def _build_display_drive_frame(self):
        with ui.CollapsableFrame(title="Optional Display Drive Settings", collapsed=True, height=0):
            with ui.VStack(spacing=5, height=0):
                with ui.HStack(height=24, spacing=6):
                    self._display_drive_checkbox = ui.CheckBox(width=24)
                    self._display_drive_checkbox.model.add_value_changed_fn(
                        lambda model: self._set_export_display_drives(model.get_value_as_bool())
                    )
                    ui.Label("Export a separate display-only ImplicitActuatorCfg", width=ui.Fraction(1))
                ui.Label(
                    "These are visual tracking gains, not transmission/output PD or inverse damping. "
                    "Starting values are from the Schaeffler leg; retune for the asset inertia and simulation "
                    "timestep. Geometry cannot determine suitable gains. Nothing is applied to the USD stage.",
                    word_wrap=True,
                    height=0,
                )
                self._display_drive_controls = ui.VStack(spacing=5, height=0, enabled=False)
                with self._display_drive_controls:
                    for kind, units, defaults in (
                        ("prismatic", ("N/m", "N*s/m", "N"), ("20000", "200", "2000")),
                        ("revolute", ("N*m/rad", "N*m*s/rad", "N*m"), ("5000", "50", "200")),
                    ):
                        ui.Label(kind.capitalize() + " display joints", height=24)
                        for name, unit, default in zip(("stiffness", "damping", "effort_limit"), units, defaults):
                            self._add_text_field(
                                f"{name.replace('_', ' ').capitalize()} ({unit})",
                                f"display_drive_{kind}_{name}",
                                default_value=default,
                            )

    def _set_export_display_drives(self, enabled: bool):
        self._export_display_drives = enabled
        self._display_drive_controls.enabled = enabled
        self._invalidate_preview()

    def _build_linear_linkage_frame(self):
        self._linear_linkage_frame = ui.CollapsableFrame(
            title="Type 1 Geometry (required)",
            collapsed=False,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._linear_linkage_frame:
            with ui.VStack(spacing=5, height=0):
                self._add_path_field("A - actuator mount", "linkage_actuator_mount_xform")
                self._linkage_input_pivot_row = self._add_path_field(
                    "P - input pivot (4-Bar)", "linkage_input_pivot_xform"
                )
                self._add_path_field("O - output pivot", "linkage_output_pivot_xform")
                self._add_path_field("B - driven pin at home", "linkage_driven_pin_home_xform")
                self._add_path_field("C - output pin at home", "linkage_output_pin_home_xform")
                self._add_linear_linkage_zero_length_controls()

    def _build_linear_frame(self):
        self._linear_frame = ui.CollapsableFrame(
            title="Type 2 Geometry (required)",
            collapsed=False,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._linear_frame:
            with ui.VStack(spacing=5, height=0):
                self._add_path_field("Base anchor 5", "base_anchor_5_xform")
                self._add_path_field("Base anchor 6", "base_anchor_6_xform")
                self._add_path_field("Foot anchor 5", "linear_foot_anchor_5_xform")
                self._add_path_field("Foot anchor 6", "linear_foot_anchor_6_xform")
                self._add_linear_zero_length_controls()

    def _build_rotary_frame(self):
        self._rotary_frame = ui.CollapsableFrame(
            title="Type 3 Geometry (required)",
            collapsed=False,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._rotary_frame:
            with ui.VStack(spacing=5, height=0):
                self._add_path_field("Foot anchor 5", "rotary_foot_anchor_5_xform")
                self._add_path_field("Foot anchor 6", "rotary_foot_anchor_6_xform")
                self._add_path_field("Motor center 5", "motor_center_5_xform")
                self._add_path_field("Motor center 6", "motor_center_6_xform")
                self._add_path_field("Crank frame 5", "crank_frame_5_xform")
                self._add_path_field("Crank frame 6", "crank_frame_6_xform")
                self._add_path_field("Crank pin ref 5", "crank_pin_reference_5_xform")
                self._add_path_field("Crank pin ref 6", "crank_pin_reference_6_xform")
                self._add_text_field("Motor 5 name (optional)", "virtual_motor_5_name", default_value="virtual_motor_5")
                self._add_text_field("Motor 6 name (optional)", "virtual_motor_6_name", default_value="virtual_motor_6")

    def _build_output_frame(self):
        self._output_frame = ui.CollapsableFrame(
            title="Generated Python Preview",
            collapsed=False,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        )
        with self._output_frame:
            with ui.ScrollingFrame(
                height=320,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            ):
                self._preview_label = ui.Label("", word_wrap=False)

    def _build_footer(self):
        self._footer = ui.VStack(spacing=5, height=0)
        with self._footer:
            self._add_text_field("Save to", "output_path", default_value="tmp/parallel_transmission_generated_cfg.py")
            with ui.HStack(height=30, spacing=6):
                ui.Button(
                    "Generate Preview",
                    width=150,
                    tooltip="Read the current USD stage and inputs, validate geometry, and refresh the preview.",
                    clicked_fn=self._on_generate_preview,
                )
                ui.Button(
                    "Save File",
                    width=100,
                    tooltip=(
                        "Regenerate from current inputs and USD, then save. Invalid geometry leaves the file unchanged."
                    ),
                    clicked_fn=self._on_save_file,
                )
                ui.Button(
                    "Clear",
                    width=80,
                    tooltip="Clear the preview and calibration summary.",
                    clicked_fn=self._on_clear_preview,
                )
            self._preview_state_label = ui.Label("", word_wrap=True, height=0)
            with ui.ScrollingFrame(
                height=72,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            ):
                self._status_label = ui.Label("", word_wrap=True, height=0, tooltip="Status, errors, and warnings.")

    def _add_text_field(self, label: str, key: str, default_value: str = ""):
        tooltip = self._field_tooltip(key)
        with ui.HStack(height=24, spacing=6):
            ui.Label(label, width=190, tooltip=tooltip)
            self._add_inline_text_field(key, default_value, tooltip=tooltip)

    def _add_path_field(self, label: str, key: str, default_value: str = ""):
        tooltip = self._field_tooltip(key)
        with ui.HStack(height=24, spacing=6) as row:
            ui.Label(label, width=190, tooltip=tooltip)
            self._add_inline_text_field(key, default_value, tooltip=tooltip)
            ui.Button(
                "Sel",
                width=44,
                tooltip=f"Copy the currently selected USD prim path into {key}.",
                clicked_fn=lambda key=key: self._fill_from_selection(key),
            )
        return row

    def _add_optional_range_fields(self, label: str, min_key: str, max_key: str):
        with ui.HStack(height=24, spacing=6):
            ui.Label(label, width=190, tooltip=self._field_tooltip(min_key))
            ui.Label("min", width=30, tooltip=self._field_tooltip(min_key))
            self._add_inline_text_field(min_key)
            ui.Label("max", width=30, tooltip=self._field_tooltip(max_key))
            self._add_inline_text_field(max_key)

    def _add_linear_linkage_zero_length_controls(self):
        tooltip = self._field_tooltip("linkage_zero_length")
        with ui.HStack(height=28, spacing=6):
            ui.Label("Home length (m)", width=190, tooltip=tooltip)
            ui.Button("Measure", width=80, tooltip=tooltip, clicked_fn=self._on_calculate_linear_linkage_zero_length)
            ui.Button(
                "Calibrate from USD",
                width=140,
                tooltip=(
                    "Select a prismatic display joint first. Derive direction and reference coordinate from its "
                    "USD joint frames, then calculate scale and offset together using the existing A/B markers."
                ),
                clicked_fn=self._on_calibrate_linear_displays,
            )
            self._linear_linkage_zero_length_label = ui.Label("Last: l0=-- m", width=ui.Fraction(1), tooltip=tooltip)

    def _add_linear_zero_length_controls(self):
        tooltip = self._field_tooltip("linear_zero_lengths")
        with ui.HStack(height=28, spacing=6):
            ui.Label("Home lengths (m)", width=190, tooltip=tooltip)
            ui.Button(
                "Measure",
                width=80,
                tooltip=tooltip,
                clicked_fn=self._on_calculate_linear_zero_lengths,
            )
            ui.Button(
                "Calibrate from USD",
                width=140,
                tooltip=(
                    "Calibrate selected prismatic displays using their USD frames and existing anchor markers. "
                    "Both scale and offset are derived; nothing changes if either selected joint is invalid."
                ),
                clicked_fn=self._on_calibrate_linear_displays,
            )
            self._linear_zero_length_label = ui.Label("Last: l5=--, l6=-- m", width=ui.Fraction(1), tooltip=tooltip)

    def _add_inline_text_field(self, key: str, default_value: str = "", tooltip: str | None = None):
        field = ui.StringField(width=ui.Fraction(1), tooltip=self._field_tooltip(key, tooltip))
        field.model.set_value(default_value)
        self._fields[key] = field
        if key != "output_path":
            field.model.add_value_changed_fn(lambda _model: self._on_field_changed(key))

    def _on_field_changed(self, key: str):
        if self._updating_derived_fields:
            return
        self._invalidate_preview()
        if "xform" in key or "prim_path" in key:
            self._clear_linear_display_calibration()
        if self._joint_limit_source != "usd":
            return
        if key in ("linkage_output_joint_prim_path", "linkage_joint_sign", "linkage_joint_position_offset"):
            prefixes = ("linkage_output",)
        elif key in ("pitch_joint_prim_path", "roll_joint_prim_path", "joint_sign", "joint_position_offset"):
            prefixes = ("pitch", "roll")
        else:
            return
        for prefix in prefixes:
            for endpoint in ("min", "max"):
                self._set_field_text(f"{prefix}_limit_{endpoint}", "")

    def _add_joint_order_selector(self):
        tooltip = (
            "Serial revolute joint order from the transmission root link to the foot link. "
            "The actuator model output columns are still normalized to [pitch, roll]."
        )
        with ui.HStack(height=28, spacing=6):
            ui.Label("Joint order", width=190, tooltip=tooltip)
            ui.Button(
                "Pitch -> Roll",
                width=120,
                tooltip="Use when the USD chain from root to foot reaches the pitch joint before the roll joint.",
                clicked_fn=lambda: self._set_joint_order(("pitch", "roll")),
            )
            ui.Button(
                "Roll -> Pitch",
                width=120,
                tooltip="Use when the USD chain from root to foot reaches the roll joint before the pitch joint.",
                clicked_fn=lambda: self._set_joint_order(("roll", "pitch")),
            )
            self._joint_order_label = ui.Label("", width=ui.Fraction(1), tooltip=tooltip)

    def _add_command_mode_selector(
        self,
        *,
        modes: tuple[str, ...],
        selected_fn,
        selector_attr: str,
    ):
        with ui.HStack(height=28, spacing=6) as row:
            ui.Label("Command mode", width=190, tooltip="How incoming actuator commands are interpreted.")
            selector = ui.ComboBox(0, *(_COMMAND_MODE_LABELS[mode] for mode in modes), width=ui.Fraction(1))
            setattr(self, selector_attr, selector)
            selector.model.add_item_changed_fn(
                lambda model, _item: selected_fn(modes[model.get_item_value_model().as_int])
            )
        return row

    def _add_display_target_controls(self, actuator_index: int):
        """Add optional scalar and 2D visual display controls for one actuator."""

        with ui.CollapsableFrame(
            title=f"Actuator {actuator_index} Visual Targets",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        ):
            with ui.VStack(spacing=5, height=0):
                self._add_scalar_display_controls(actuator_index)
                self._add_pair_display_controls(actuator_index)

    def _add_scalar_display_controls(self, actuator_index: int):
        with ui.CollapsableFrame(
            title="Scalar Linear/Rotary Joint",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        ):
            with ui.VStack(spacing=5, height=0):
                self._add_display_scalar_type_selector(actuator_index)
                self._add_display_scalar_source_selector(actuator_index)
                self._add_text_field("DOF name", f"display_scalar_joint_{actuator_index}_name")
                self._add_path_field("Joint prim", f"display_scalar_joint_{actuator_index}_prim_path")
                self._add_text_field("Scale", f"display_scalar_joint_scale_{actuator_index}", default_value="1.0")
                self._add_text_field(
                    "Offset (m or rad)", f"display_scalar_joint_offset_{actuator_index}", default_value="0.0"
                )
                ui.Label(
                    "Type 2 prismatic scale/offset are derived from USD and read-only. "
                    "Other scalar mappings remain manual.",
                    word_wrap=True,
                    height=0,
                )

    def _add_pair_display_controls(self, actuator_index: int):
        tooltip = self._field_tooltip(f"display_pair_joint_{actuator_index}_source")
        with ui.CollapsableFrame(
            title="2D Revolute Rod Joints",
            collapsed=True,
            width=ui.Fraction(1),
            height=0,
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
        ):
            with ui.VStack(spacing=5, height=0):
                with ui.HStack(height=24, spacing=6):
                    ui.Label("Source", width=190, tooltip=tooltip)
                    setattr(
                        self,
                        f"_display_pair_source_{actuator_index}_label",
                        ui.Label("", width=ui.Fraction(1), tooltip=tooltip),
                    )
                self._add_text_field("2R DOF names", f"display_pair_joint_{actuator_index}_names")
                self._add_path_field("Joint 0 prim", f"display_pair_joint_{actuator_index}_0_prim_path")
                self._add_path_field("Joint 1 prim", f"display_pair_joint_{actuator_index}_1_prim_path")
                self._add_text_field("Scale", f"display_pair_joint_scale_{actuator_index}", default_value="1.0")
                self._add_text_field("Offset (rad)", f"display_pair_joint_offset_{actuator_index}", default_value="0.0")

    def _add_display_scalar_type_selector(self, actuator_index: int):
        tooltip = self._field_tooltip(f"display_scalar_joint_{actuator_index}_type")
        with ui.HStack(height=28, spacing=6):
            ui.Label("Type", width=190, tooltip=tooltip)
            for joint_type in _DISPLAY_SCALAR_JOINT_TYPES:
                ui.Button(
                    joint_type,
                    width=96,
                    tooltip=f"Use a {joint_type} scalar visual display joint target.",
                    clicked_fn=lambda joint_type=joint_type, actuator_index=actuator_index: (
                        self._set_display_scalar_joint_type(actuator_index, joint_type)
                    ),
                )
            setattr(
                self,
                f"_display_scalar_joint_type_{actuator_index}_label",
                ui.Label("", width=ui.Fraction(1), tooltip=tooltip),
            )

    def _add_linear_linkage_display_type_selector(self):
        tooltip = "Select the scalar Type 1 display joint type."
        with ui.HStack(height=28, spacing=6):
            ui.Label("Type", width=190, tooltip=tooltip)
            for joint_type in _DISPLAY_SCALAR_JOINT_TYPES:
                ui.Button(
                    joint_type,
                    width=96,
                    tooltip=f"Use a {joint_type} Type 1 display joint.",
                    clicked_fn=lambda joint_type=joint_type: self._set_linear_linkage_display_joint_type(joint_type),
                )
            self._linear_linkage_display_joint_type_label = ui.Label("", width=ui.Fraction(1), tooltip=tooltip)

    def _add_display_scalar_source_selector(self, actuator_index: int):
        tooltip = self._field_tooltip(f"display_scalar_joint_{actuator_index}_source")
        with ui.HStack(height=28, spacing=6):
            ui.Label("Source", width=190, tooltip=tooltip)
            for source in _DISPLAY_SCALAR_SOURCES:
                ui.Button(
                    source,
                    width=122,
                    tooltip=self._display_source_tooltip(source),
                    clicked_fn=lambda source=source, actuator_index=actuator_index: self._set_display_scalar_source(
                        actuator_index, source
                    ),
                )
            setattr(
                self,
                f"_display_scalar_source_{actuator_index}_label",
                ui.Label("", width=ui.Fraction(1), tooltip=tooltip),
            )

    def _field_tooltip(self, key: str, fallback: str | None = None) -> str:
        return _FIELD_TOOLTIPS.get(key, "" if fallback is None else fallback)

    def _set_mode(self, mode: str):
        if mode not in _ACTUATOR_MODES:
            raise ValueError(f"Unsupported actuator type: {mode}")
        self._mode = mode
        if hasattr(self, "_mode_selector"):
            model = self._mode_selector.model.get_item_value_model()
            if model.as_int != _ACTUATOR_MODES.index(mode):
                model.set_value(_ACTUATOR_MODES.index(mode))
        is_linear_linkage = mode in _LINEAR_LINKAGE_MODES
        for name, visible in (
            ("_linear_linkage_command_row", is_linear_linkage),
            ("_linear_command_row", mode == _LINEAR_MODE),
            ("_rotary_command_row", mode == _ROTARY_MODE),
            ("_linear_linkage_numerical_controls", is_linear_linkage),
            ("_parallel_numerical_controls", not is_linear_linkage),
            ("_linkage_input_pivot_row", mode == _FOUR_BAR_MODE),
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.visible = visible
        if hasattr(self, "_linkage_rod_frames"):
            self._linkage_rod_frames["p"].title = (
                "P: input rocker P -> B" if mode == _FOUR_BAR_MODE else "O: bell-crank arm O -> B"
            )
            self._linkage_rod_frames["c"].title = (
                "C: coupler C -> B (relative to output)"
                if mode == _FOUR_BAR_MODE
                else "C: bell-crank C -> B (constant relative angle)"
            )
        if hasattr(self, "_linear_linkage_stage_frame"):
            self._linear_linkage_stage_frame.visible = is_linear_linkage
        if hasattr(self, "_linear_linkage_limits_frame"):
            self._linear_linkage_limits_frame.visible = is_linear_linkage
        if hasattr(self, "_linear_linkage_display_frame"):
            self._linear_linkage_display_frame.visible = is_linear_linkage
        if hasattr(self, "_linear_linkage_frame"):
            self._linear_linkage_frame.visible = is_linear_linkage
        if hasattr(self, "_stage_frame"):
            self._stage_frame.visible = not is_linear_linkage
        if hasattr(self, "_limits_frame"):
            self._limits_frame.visible = not is_linear_linkage
        if hasattr(self, "_display_frame"):
            self._display_frame.visible = not is_linear_linkage
        if hasattr(self, "_linear_frame"):
            self._linear_frame.visible = mode == _LINEAR_MODE
        if hasattr(self, "_rotary_frame"):
            self._rotary_frame.visible = mode == _ROTARY_MODE
        if not is_linear_linkage:
            for actuator_index in getattr(self, "_display_scalar_sources", {}):
                self._set_display_scalar_source(actuator_index, self._display_scalar_sources[actuator_index])
            self._set_display_pair_source_labels()
        self._sync_linear_display_fields()
        self._invalidate_preview()

    def _set_joint_order(self, order: tuple[str, str]):
        self._joint_order = list(order)
        if hasattr(self, "_joint_order_label"):
            self._joint_order_label.text = f"Selected: {order[0]} -> {order[1]}"
        self._invalidate_preview()

    def _set_joint_limit_source(self, source: str):
        if source not in _JOINT_LIMIT_SOURCES:
            raise ValueError(f"Unsupported output limit source: {source}")
        self._joint_limit_source = source
        model = self._joint_limit_source_selector.model.get_item_value_model()
        if model.as_int != _JOINT_LIMIT_SOURCES.index(source):
            model.set_value(_JOINT_LIMIT_SOURCES.index(source))
        for prefix in _OUTPUT_LIMIT_PREFIXES:
            for endpoint in ("min", "max"):
                key = f"{prefix}_limit_{endpoint}"
                self._fields[key].enabled = source == "custom"
                if source == "usd":
                    self._set_field_text(key, "")
        self._joint_limit_source_label.text = (
            "USD limits are reread on every Generate/Save and converted using the current sign/offset. "
            "Unbounded ranges are omitted with a warning."
            if source == "usd"
            else "Enter finite model-coordinate working ranges within USD bounds. Recheck custom values after "
            "changing the output joints or mapping; Load USD Limit(s) can seed the fields."
        )
        self._invalidate_preview()

    def _set_linear_linkage_command_mode(self, command_mode: str):
        if command_mode not in _LINEAR_LINKAGE_COMMAND_MODES:
            raise ValueError(f"Unsupported Type 1 command mode: {command_mode}")
        self._linear_linkage_command_mode = command_mode
        self._sync_command_selector(
            "_linear_linkage_command_mode_selector", _LINEAR_LINKAGE_COMMAND_MODES, command_mode
        )

    def _set_linear_command_mode(self, command_mode: str):
        if command_mode not in _LINEAR_COMMAND_MODES:
            raise ValueError(f"Unsupported linear command mode: {command_mode}")
        self._linear_command_mode = command_mode
        self._sync_command_selector("_linear_command_mode_selector", _LINEAR_COMMAND_MODES, command_mode)

    def _set_rotary_command_mode(self, command_mode: str):
        if command_mode not in _ROTARY_COMMAND_MODES:
            raise ValueError(f"Unsupported rotary command mode: {command_mode}")
        self._rotary_command_mode = command_mode
        self._sync_command_selector("_rotary_command_mode_selector", _ROTARY_COMMAND_MODES, command_mode)

    def _sync_command_selector(self, selector_attr: str, modes: tuple[str, ...], command_mode: str):
        selector = getattr(self, selector_attr, None)
        if selector is not None:
            model = selector.model.get_item_value_model()
            index = modes.index(command_mode)
            if model.as_int != index:
                model.set_value(index)
            selector.tooltip = f"{_COMMAND_MODE_LABELS[command_mode]}\ncommand_mode='{command_mode}'"
        self._invalidate_preview()

    def _set_display_scalar_joint_type(self, actuator_index: int, joint_type: str):
        if joint_type not in _DISPLAY_SCALAR_JOINT_TYPES:
            raise ValueError(f"Unsupported scalar display joint type: {joint_type}")
        self._display_scalar_joint_types[actuator_index] = joint_type
        label = getattr(self, f"_display_scalar_joint_type_{actuator_index}_label", None)
        if label is not None:
            label.text = f"Selected: {joint_type}"
        self._sync_linear_display_fields()
        self._invalidate_preview()

    def _set_linear_linkage_display_joint_type(self, joint_type: str):
        if joint_type not in _DISPLAY_SCALAR_JOINT_TYPES:
            raise ValueError(f"Unsupported Type 1 scalar display joint type: {joint_type}")
        self._linear_linkage_display_joint_type = joint_type
        if hasattr(self, "_linear_linkage_display_joint_type_label"):
            self._linear_linkage_display_joint_type_label.text = f"Selected: {joint_type}"
        self._sync_linear_display_fields()
        self._invalidate_preview()

    def _set_display_scalar_source(self, actuator_index: int, source: str):
        requested_source = source
        source = self._normalize_scalar_display_source(source)
        self._display_scalar_sources[actuator_index] = source
        label = getattr(self, f"_display_scalar_source_{actuator_index}_label", None)
        if label is not None:
            label.text = f"Selected: {source}"
        if requested_source != source and hasattr(self, "_status_label"):
            self._set_status(
                f"Scalar source '{requested_source}' is not available in {self._mode} mode; using '{source}'."
            )
        self._sync_linear_display_fields()
        self._invalidate_preview()

    def _linear_display_field_groups(self):
        yield (
            self._mode in _LINEAR_LINKAGE_MODES and self._linear_linkage_display_joint_type == "prismatic",
            ("linkage_display_joint_scale", "linkage_display_joint_offset"),
        )
        for index in (5, 6):
            yield (
                self._mode == _LINEAR_MODE and self._display_scalar_joint_types[index] == "prismatic",
                (f"display_scalar_joint_scale_{index}", f"display_scalar_joint_offset_{index}"),
            )

    def _set_derived_field_text(self, key: str, value: str):
        self._updating_derived_fields = True
        try:
            self._set_field_text(key, value)
        finally:
            self._updating_derived_fields = False

    def _clear_linear_display_calibration(self):
        for automatic, keys in self._linear_display_field_groups():
            if automatic:
                for key in keys:
                    self._set_derived_field_text(key, "")

    def _sync_linear_display_fields(self):
        for automatic, keys in self._linear_display_field_groups():
            for key, default in zip(keys, ("1.0", "0.0")):
                if key not in getattr(self, "_fields", {}):
                    continue
                self._fields[key].enabled = not automatic
                if automatic or not self._field_text(key):
                    self._set_derived_field_text(key, "" if automatic else default)

    def _show_linear_display_calibration(self, targets: list[dict[str, Any]]):
        for target in targets:
            if target["joint_type"] != "prismatic" or target["source"] not in ("linear_length", "actuator_position"):
                continue
            if self._mode in _LINEAR_LINKAGE_MODES:
                keys = ("linkage_display_joint_scale", "linkage_display_joint_offset")
            elif self._mode == _LINEAR_MODE:
                index = target["actuator_index"] + 5
                keys = (f"display_scalar_joint_scale_{index}", f"display_scalar_joint_offset_{index}")
            else:
                continue
            for key, parameter in zip(keys, ("position_scale", "position_offset")):
                self._set_derived_field_text(key, self._format_config_float(target[parameter]))

    def _normalize_scalar_display_source(self, source: str) -> str:
        if source == "linear_length" and self._mode != _LINEAR_MODE:
            return self._default_scalar_display_source()
        if source == "motor_position" and self._mode != _ROTARY_MODE:
            return self._default_scalar_display_source()
        if source not in _DISPLAY_SCALAR_SOURCES:
            raise ValueError(f"Unsupported scalar display source: {source}")
        return source

    def _set_display_pair_source_labels(self):
        source = self._rod_pose_source()
        for actuator_index in (5, 6):
            label = getattr(self, f"_display_pair_source_{actuator_index}_label", None)
            if label is not None:
                label.text = f"Selected: {source}"

    def _default_scalar_display_source(self) -> str:
        return "linear_length" if self._mode == _LINEAR_MODE else "motor_position"

    def _rod_pose_source(self) -> str:
        return "linear_rod_pose" if self._mode == _LINEAR_MODE else "rotary_rod_pose"

    @staticmethod
    def _display_source_tooltip(source: str) -> str:
        if source == "linear_length":
            return "Drive a scalar display joint from Type 2 linear actuator length."
        if source == "motor_position":
            return "Drive a scalar display joint from Type 3 virtual motor position."
        return f"Drive a scalar display joint from '{source}'."

    def _fill_from_selection(self, key: str):
        try:
            path = self._selected_prim_path()
            if key in _JOINT_PATH_NAME_FIELDS:
                self._set_joint_path(key, path)
            else:
                self._set_field_text(key, path)
            self._set_status(f"Copied selected prim into {key}.")
        except Exception as exc:
            self._set_error(exc)

    def _set_joint_path(self, path_key: str, path: str):
        name_key, default_name = _JOINT_PATH_NAME_FIELDS[path_key]
        previous_path = self._field_text(path_key)
        current_name = self._field_text(name_key)
        if current_name in ("", default_name, Path(previous_path).name):
            self._set_field_text(name_key, Path(path).name)
        self._set_field_text(path_key, path)

    def _on_calculate_linear_linkage_zero_length(self):
        try:
            length = self._calculate_linear_linkage_zero_length()
            self._set_linear_linkage_zero_length_label(length)
            self._set_status(f"Calculated Type 1 zero-pose actuator length: l0={self._format_label_float(length)}.")
        except Exception as exc:
            self._set_error(exc)

    def _on_calibrate_linear_displays(self):
        try:
            self._invalidate_preview()
            generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
            if self._mode in _LINEAR_LINKAGE_MODES and self._linear_linkage_display_joint_type == "prismatic":
                targets = [
                    self._linear_linkage_scalar_joint_target(
                        generator=generator, root_link_path=self._required_text("linkage_root_link_prim_path")
                    )
                ]
            elif self._mode == _LINEAR_MODE:
                targets = [
                    self._display_scalar_joint_target(
                        generator=generator,
                        root_link_path=self._required_text("root_link_prim_path"),
                        display_index=index,
                    )
                    for index in (5, 6)
                    if self._display_scalar_joint_types[index] == "prismatic"
                ]
            else:
                targets = []
            targets = [target for target in targets if target is not None]
            if not targets:
                raise ValueError(
                    "Select at least one Type 1/Type 2 prismatic display joint and its endpoint markers first."
                )
            # Publish all results together, only after every selected slider has passed calibration.
            self._show_linear_display_calibration(targets)
            self._set_status("Calibrated from current USD.\n" + "\n".join(generator.display_calibration_summary))
        except Exception as exc:
            self._clear_linear_display_calibration()
            self._set_error(exc)

    def _calculate_linear_linkage_zero_length(self) -> float:
        if self._mode not in _LINEAR_LINKAGE_MODES:
            raise ValueError("Type 1 zero-pose length calculation is only available in 3-Bar or 4-Bar mode.")
        generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
        return generator.calculate_linear_linkage_zero_length(
            root_link_path=self._required_text("linkage_root_link_prim_path"),
            actuator_mount_xform=self._required_text("linkage_actuator_mount_xform"),
            driven_pin_home_xform=self._required_text("linkage_driven_pin_home_xform"),
        )

    def _set_linear_linkage_zero_length_label(self, length: float):
        label = getattr(self, "_linear_linkage_zero_length_label", None)
        if label is not None:
            label.text = f"Last: l0={self._format_label_float(length)} m"

    def _on_calculate_linear_zero_lengths(self):
        try:
            lengths = self._calculate_linear_zero_lengths()
            self._set_linear_zero_length_label(lengths)
            self._set_status(
                "Calculated Type 2 zero-pose lengths: "
                f"l5={self._format_label_float(lengths[0])}, l6={self._format_label_float(lengths[1])}."
            )
        except Exception as exc:
            self._set_error(exc)

    def _calculate_linear_zero_lengths(self) -> list[float]:
        if self._mode != _LINEAR_MODE:
            raise ValueError("Zero-pose length calculation is only available in Dual Linear mode.")
        generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
        return generator.calculate_dual_linear_zero_lengths(
            root_link_path=self._required_text("root_link_prim_path"),
            foot_link_path=self._required_text("foot_link_prim_path"),
            base_anchor_xforms=[
                self._required_text("base_anchor_5_xform"),
                self._required_text("base_anchor_6_xform"),
            ],
            foot_anchor_xforms=[
                self._required_text("linear_foot_anchor_5_xform"),
                self._required_text("linear_foot_anchor_6_xform"),
            ],
        )

    def _set_linear_zero_length_label(self, lengths: list[float]):
        label = getattr(self, "_linear_zero_length_label", None)
        if label is not None:
            label.text = f"Last: l5={self._format_label_float(lengths[0])}, l6={self._format_label_float(lengths[1])} m"

    def _on_auto_chain(self):
        try:
            generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
            joint_paths = generator.discover_pitch_roll_joint_paths(
                root_link_path=self._field_text("root_link_prim_path"),
                foot_link_path=self._field_text("foot_link_prim_path"),
                kinematic_joint_order=self._kinematic_joint_order(),
            )
            self._set_joint_path("pitch_joint_prim_path", joint_paths["pitch"])
            self._set_joint_path("roll_joint_prim_path", joint_paths["roll"])
            self._set_status("Discovered pitch/roll joints and filled DOF names; custom names were preserved.")
        except Exception as exc:
            self._set_error(exc)

    def _on_auto_output_joint(self):
        try:
            generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
            joint_path = generator.discover_output_joint_path(
                root_link_path=self._required_text("linkage_root_link_prim_path"),
                output_link_path=self._required_text("linkage_output_link_prim_path"),
            )
            self._set_joint_path("linkage_output_joint_prim_path", joint_path)
            self._set_status(
                f"Discovered Type 1 joint: {joint_path}. DOF name: {self._field_text('linkage_output_joint_name')}. "
                "Custom names are preserved."
            )
        except Exception as exc:
            self._set_error(exc)

    def _on_load_linear_linkage_usd_limit(self):
        try:
            generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
            isaac_limits = generator.read_revolute_joint_limits(self._required_text("linkage_output_joint_prim_path"))
            signs, offsets = self._joint_mapping("linkage_joint_sign", "linkage_joint_position_offset", count=1)
            model_limits = generator.convert_isaac_joint_limits_to_model(
                isaac_limits,
                joint_sign=signs[0],
                joint_position_offset=offsets[0],
            )
            self._set_field_text("linkage_output_limit_min", self._format_config_float(model_limits[0]))
            self._set_field_text("linkage_output_limit_max", self._format_config_float(model_limits[1]))
            self._set_status("Loaded the Type 1 USD output limit and converted it from Isaac to model coordinates.")
        except Exception as exc:
            self._set_error(exc)

    def _on_load_pitch_roll_usd_limits(self):
        try:
            generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
            signs, offsets = self._joint_mapping("joint_sign", "joint_position_offset", count=2)
            converted_limits: dict[str, tuple[float, float]] = {}
            for model_index, motion_name in enumerate(("pitch", "roll")):
                isaac_limits = generator.read_revolute_joint_limits(
                    self._required_text(f"{motion_name}_joint_prim_path")
                )
                converted_limits[motion_name] = generator.convert_isaac_joint_limits_to_model(
                    isaac_limits,
                    joint_sign=signs[model_index],
                    joint_position_offset=offsets[model_index],
                )

            for motion_name, model_limits in converted_limits.items():
                self._set_field_text(f"{motion_name}_limit_min", self._format_config_float(model_limits[0]))
                self._set_field_text(f"{motion_name}_limit_max", self._format_config_float(model_limits[1]))
            self._set_status("Loaded the pitch/roll USD limits and converted them from Isaac to model coordinates.")
        except Exception as exc:
            self._set_error(exc)

    def _on_generate_preview(self):
        try:
            self._refresh_preview()
            self._set_generation_status("Generated preview from the current USD stage.")
        except Exception as exc:
            self._set_error(exc)

    def _on_save_file(self):
        try:
            self._refresh_preview()
            output_path = self._output_path()
            if output_path.parent:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(self._generated_text, encoding="utf-8")
            self._set_generation_status(f"Saved generated cfg snippet to: {output_path}")
        except Exception as exc:
            self._set_error(exc)

    def _on_clear_preview(self):
        self._invalidate_preview()
        self._set_status("Preview cleared.")

    def _invalidate_preview(self):
        self._generated_text = ""
        self._generation_warnings = ()
        self._display_calibration_summary = ()
        for name, text in (
            ("_preview_label", ""),
            ("_preview_state_label", "Preview not current. Generate or Save to read the current USD stage."),
            ("_calibration_summary_label", "Generate Preview or Save File to derive calibration from USD."),
        ):
            label = getattr(self, name, None)
            if label is not None:
                label.text = text

    def _refresh_preview(self):
        # Always reread USD: a stage edit need not change any form field.
        self._invalidate_preview()
        self._clear_linear_display_calibration()
        kwargs = self._build_kwargs()
        text = self._format_cfg_snippet(kwargs)
        summary = self._format_calibration_summary(kwargs)
        self._show_linear_display_calibration(kwargs.get("display_joint_targets", []))
        self._generated_text = text
        self._preview_label.text = text
        self._calibration_summary_label.text = summary
        self._preview_state_label.text = "Preview is a USD snapshot. Save always regenerates from the current stage."

    def _format_calibration_summary(self, kwargs: dict[str, Any]) -> str:
        lines = [
            "Authored home: physical joint zero assumed, not verified.",
            f"Model mapping: q_model = {kwargs['joint_sign']} * q_isaac + {kwargs['joint_position_offset']} rad",
            f"Output limit source: {self._joint_limit_source}",
        ]
        if self._mode in _LINEAR_LINKAGE_MODES:
            length = math.dist(kwargs["actuator_mount"], kwargs["driven_pin_home"])
            lines.extend(
                (
                    f"Output DOF: {kwargs['output_joint_name']}; root-frame axis: {kwargs['joint_axis']}",
                    f"Home A-B length: {self._format_label_float(length)} m",
                    f"Model output limits (rad): {kwargs.get('output_joint_limit', 'not specified; USD unchanged')}",
                )
            )
            if "output_joint_limit" in kwargs:
                lines.append("Type 1 range check: sampled closure/display feasibility, not a continuous proof.")
        else:
            lines.append(f"Output DOFs [pitch, roll]: {kwargs['output_joint_names']}")
            for motion, axis in zip(kwargs["kinematic_joint_order"], kwargs["joint_axes"]):
                lines.append(f"Root-frame {motion} axis: {axis}")
            for motion in ("pitch", "roll"):
                limits = kwargs.get(motion + "_limit", "not specified; USD unchanged")
                lines.append(f"Model {motion} limits (rad): {limits}")
            if self._mode == _ROTARY_MODE:
                lines.append(
                    f"Motor branches: {kwargs['branch_sign']}; phase offsets (rad): {kwargs['motor_phase_offset']}"
                )
        for target in kwargs.get("display_joint_targets", []):
            if "joint_axes" not in target:
                continue
            lines.append(
                f"Display {', '.join(target['joint_names'])}: axes {target['joint_axes']}; "
                f"limits (rad) {target['joint_position_limits']}"
            )
            lines.append(f"  Derived zero line (m): {target['reference_line_start']} -> {target['reference_line_end']}")
        lines.extend(getattr(self, "_display_calibration_summary", ()))
        return "\n".join(lines)

    def _build_kwargs(self) -> dict[str, Any]:
        self._generation_warnings = ()
        generator = ParallelTransmissionUsdCfgGenerator(self._current_stage())
        if self._mode in _LINEAR_LINKAGE_MODES:
            kwargs = self._build_linear_linkage_kwargs(generator)
            self._apply_output_joint_limits(kwargs, generator)
            generator.validate_linear_linkage_limits(kwargs)
            self._generation_warnings = generator.generation_warnings
            self._display_calibration_summary = generator.display_calibration_summary
            return kwargs

        common = {
            "transmission_root_link": self._required_text("transmission_root_link"),
            "foot_link_name": self._required_text("foot_link_name"),
            "link_prim_paths": {
                self._required_text("transmission_root_link"): self._required_text("root_link_prim_path"),
                self._required_text("foot_link_name"): self._required_text("foot_link_prim_path"),
            },
            "output_joint_prim_paths": {
                "pitch": self._required_text("pitch_joint_prim_path"),
                "roll": self._required_text("roll_joint_prim_path"),
            },
            "kinematic_joint_order": self._kinematic_joint_order(),
            "output_joint_names": self._output_joint_names(),
        }

        if self._mode == _LINEAR_MODE:
            kwargs = generator.build_dual_linear_kwargs(
                **common,
                base_anchor_5_xform=self._required_text("base_anchor_5_xform"),
                base_anchor_6_xform=self._required_text("base_anchor_6_xform"),
                foot_anchor_5_xform=self._required_text("linear_foot_anchor_5_xform"),
                foot_anchor_6_xform=self._required_text("linear_foot_anchor_6_xform"),
            )
            kwargs["command_mode"] = self._linear_command_mode
        else:
            kwargs = generator.build_dual_rotary_crank_kwargs(
                **common,
                foot_anchor_5_xform=self._required_text("rotary_foot_anchor_5_xform"),
                foot_anchor_6_xform=self._required_text("rotary_foot_anchor_6_xform"),
                motor_center_5_xform=self._required_text("motor_center_5_xform"),
                motor_center_6_xform=self._required_text("motor_center_6_xform"),
                crank_frame_5_xform=self._required_text("crank_frame_5_xform"),
                crank_frame_6_xform=self._required_text("crank_frame_6_xform"),
                crank_pin_reference_5_xform=self._required_text("crank_pin_reference_5_xform"),
                crank_pin_reference_6_xform=self._required_text("crank_pin_reference_6_xform"),
            )
            kwargs["command_mode"] = self._rotary_command_mode
            virtual_motor_names = self._paired_optional_text("virtual_motor_5_name", "virtual_motor_6_name")
            if virtual_motor_names is not None:
                kwargs["virtual_motor_names"] = virtual_motor_names

        joint_sign, joint_position_offset = self._joint_mapping("joint_sign", "joint_position_offset", count=2)
        kwargs["joint_sign"] = joint_sign
        kwargs["joint_position_offset"] = joint_position_offset
        self._apply_optional_parameters(
            kwargs,
            generator=generator,
            root_link_path=common["link_prim_paths"][common["transmission_root_link"]],
        )
        self._apply_output_joint_limits(kwargs, generator)
        if self._mode == _LINEAR_MODE:
            generator.validate_dual_linear_display_limits(kwargs)
        self._generation_warnings = generator.generation_warnings
        self._display_calibration_summary = generator.display_calibration_summary
        return kwargs

    def _apply_output_joint_limits(self, kwargs: dict[str, Any], generator: ParallelTransmissionUsdCfgGenerator):
        if self._mode in _LINEAR_LINKAGE_MODES:
            specs = [("output_joint_limit", "linkage_output", "linkage_output_joint_prim_path")]
            signs, offsets = [kwargs["joint_sign"]], [kwargs["joint_position_offset"]]
        else:
            specs = [(f"{motion}_limit", motion, f"{motion}_joint_prim_path") for motion in ("pitch", "roll")]
            signs, offsets = kwargs["joint_sign"], kwargs["joint_position_offset"]
        resolved = []
        for (target, prefix, path_key), sign, offset in zip(specs, signs, offsets):
            custom = None
            if self._joint_limit_source == "custom":
                custom = self._optional_float_pair(f"{prefix}_limit_min", f"{prefix}_limit_max")
                if custom is None:
                    raise ValueError(f"Custom limit mode requires both {prefix} model-coordinate endpoints.")
            limits = generator.resolve_output_joint_limits(
                self._required_text(path_key), joint_sign=sign, joint_position_offset=offset, custom_limits=custom
            )
            resolved.append((target, prefix, limits))
        # Resolve both pitch/roll ranges before changing either field pair.
        for target, prefix, limits in resolved:
            if limits is not None:
                kwargs[target] = limits
            if self._joint_limit_source == "usd":
                for index, endpoint in enumerate(("min", "max")):
                    self._set_field_text(
                        f"{prefix}_limit_{endpoint}", "" if limits is None else self._format_config_float(limits[index])
                    )

    def _build_linear_linkage_kwargs(self, generator: ParallelTransmissionUsdCfgGenerator) -> dict[str, Any]:
        common = {
            "transmission_root_link": self._required_text("linkage_transmission_root_link"),
            "output_link_name": self._required_text("linkage_output_link_name"),
            "link_prim_paths": {
                self._required_text("linkage_transmission_root_link"): self._required_text(
                    "linkage_root_link_prim_path"
                ),
                self._required_text("linkage_output_link_name"): self._required_text("linkage_output_link_prim_path"),
            },
            "output_joint_prim_path": self._required_text("linkage_output_joint_prim_path"),
            "actuator_mount_xform": self._required_text("linkage_actuator_mount_xform"),
            "output_pivot_xform": self._required_text("linkage_output_pivot_xform"),
            "driven_pin_home_xform": self._required_text("linkage_driven_pin_home_xform"),
            "output_pin_home_xform": self._required_text("linkage_output_pin_home_xform"),
            "output_joint_name": self._required_text("linkage_output_joint_name"),
        }
        if self._mode == _THREE_BAR_MODE:
            kwargs = generator.build_linear_three_bar_kwargs(**common)
        else:
            kwargs = generator.build_linear_four_bar_kwargs(
                **common,
                input_pivot_xform=self._required_text("linkage_input_pivot_xform"),
            )

        kwargs["command_mode"] = self._linear_linkage_command_mode
        joint_sign, joint_position_offset = self._joint_mapping(
            "linkage_joint_sign", "linkage_joint_position_offset", count=1
        )
        kwargs["joint_sign"] = joint_sign[0]
        kwargs["joint_position_offset"] = joint_position_offset[0]
        self._apply_linear_linkage_optional_parameters(
            kwargs,
            generator=generator,
            root_link_path=self._required_text("linkage_root_link_prim_path"),
        )
        return kwargs

    def _apply_linear_linkage_optional_parameters(
        self, kwargs: dict[str, Any], *, generator: ParallelTransmissionUsdCfgGenerator, root_link_path: str
    ):
        optional_ranges = {
            "length_limit": ("linkage_length_limit_min", "linkage_length_limit_max"),
        }
        for target_key, source_keys in optional_ranges.items():
            value = self._optional_float_pair(*source_keys)
            if value is not None:
                kwargs[target_key] = value

        optional_scalars = {
            "output_torque_limit": "linkage_output_torque_limit",
            "linear_velocity_limit": "linkage_linear_velocity_limit",
            "force_limit": "linkage_force_limit",
            "linear_stiffness": "linkage_linear_stiffness",
            "linear_damping": "linkage_linear_damping",
            "output_joint_stiffness": "linkage_output_joint_stiffness",
            "output_joint_damping": "linkage_output_joint_damping",
            "inverse_damping": "linkage_inverse_damping",
            "constraint_denominator_min": "linkage_constraint_denominator_min",
            "jacobian_abs_min": "linkage_jacobian_abs_min",
        }
        for target_key, source_key in optional_scalars.items():
            value = self._optional_float(source_key)
            if value is not None:
                kwargs[target_key] = value

        display_targets = self._linear_linkage_display_joint_targets(
            generator=generator,
            root_link_path=root_link_path,
        )
        if display_targets:
            kwargs["display_joint_targets"] = display_targets

    def _linear_linkage_display_joint_targets(
        self, *, generator: ParallelTransmissionUsdCfgGenerator, root_link_path: str
    ) -> list[dict[str, Any]]:
        targets = []
        scalar = self._linear_linkage_scalar_joint_target(generator=generator, root_link_path=root_link_path)
        if scalar is not None:
            targets.append(scalar)
        start_fields = {
            "a": "linkage_actuator_mount_xform",
            "p": "linkage_input_pivot_xform" if self._mode == _FOUR_BAR_MODE else "linkage_output_pivot_xform",
            "c": "linkage_output_pin_home_xform",
        }
        for point, source in _LINEAR_LINKAGE_ROD_SOURCES.items():
            prefix = f"linkage_display_{point}_"
            joint_name = self._field_text(prefix + "joint_name")
            joint_prim_path = self._field_text(prefix + "joint_prim_path")
            if not joint_name and not joint_prim_path:
                continue
            if not joint_name or not joint_prim_path:
                raise ValueError(f"Type 1 display {point.upper()} requires both a joint name and joint prim path.")
            targets.append(
                generator.build_display_joint_target_kwargs(
                    root_link_path=root_link_path,
                    output_link_path=self._required_text("linkage_output_link_prim_path") if point == "c" else None,
                    joint_names=[joint_name],
                    joint_type="revolute",
                    source=source,
                    actuator_index=0,
                    joint_prim_path=joint_prim_path,
                    reference_line_start_xform=self._required_text(start_fields[point]),
                    reference_line_end_xform=self._required_text("linkage_driven_pin_home_xform"),
                    position_scale=float(self._field_text(prefix + "scale") or "1.0"),
                    position_offset=float(self._field_text(prefix + "offset") or "0.0"),
                )
            )
        self._validate_unique_display_joint_names(targets)
        return targets

    def _linear_linkage_scalar_joint_target(
        self, *, generator: ParallelTransmissionUsdCfgGenerator, root_link_path: str
    ) -> dict[str, Any] | None:
        joint_name = self._field_text("linkage_display_joint_name")
        joint_prim_path = self._field_text("linkage_display_joint_prim_path")
        if not joint_name and not joint_prim_path:
            return None
        if not joint_name:
            raise ValueError("linkage_display_joint_name is required when a display joint prim path is set.")
        automatic = self._linear_linkage_display_joint_type == "prismatic"
        return generator.build_display_joint_target_kwargs(
            root_link_path=root_link_path,
            joint_names=[joint_name],
            joint_type=self._linear_linkage_display_joint_type,
            source="linear_length",
            actuator_index=0,
            joint_prim_path=joint_prim_path or None,
            reference_line_start_xform=self._required_text("linkage_actuator_mount_xform") if automatic else None,
            reference_line_end_xform=self._required_text("linkage_driven_pin_home_xform") if automatic else None,
            position_scale=1.0 if automatic else float(self._field_text("linkage_display_joint_scale") or "1.0"),
            position_offset=0.0 if automatic else float(self._field_text("linkage_display_joint_offset") or "0.0"),
        )

    def _apply_optional_parameters(
        self, kwargs: dict[str, Any], *, generator: ParallelTransmissionUsdCfgGenerator, root_link_path: str
    ):
        jacobian_det_min = self._optional_float("jacobian_det_min")
        jacobian_cond_max = self._optional_float("jacobian_cond_max")
        display_joint_targets = self._display_joint_targets(generator=generator, root_link_path=root_link_path)
        if jacobian_det_min is not None:
            kwargs["jacobian_det_min"] = jacobian_det_min
        if jacobian_cond_max is not None:
            kwargs["jacobian_cond_max"] = jacobian_cond_max
        if display_joint_targets:
            kwargs["display_joint_targets"] = display_joint_targets

    def _display_joint_targets(
        self, *, generator: ParallelTransmissionUsdCfgGenerator, root_link_path: str
    ) -> list[dict[str, Any]]:
        targets: list[dict[str, Any]] = []
        for display_index in (5, 6):
            scalar_target = self._display_scalar_joint_target(
                generator=generator,
                root_link_path=root_link_path,
                display_index=display_index,
            )
            if scalar_target is not None:
                targets.append(scalar_target)
            pair_target = self._display_pair_joint_target(
                generator=generator,
                root_link_path=root_link_path,
                display_index=display_index,
            )
            if pair_target is not None:
                targets.append(pair_target)
        self._validate_unique_display_joint_names(targets)
        return targets

    def _display_scalar_joint_target(
        self,
        *,
        generator: ParallelTransmissionUsdCfgGenerator,
        root_link_path: str,
        display_index: int,
    ) -> dict[str, Any] | None:
        joint_name = self._field_text(f"display_scalar_joint_{display_index}_name")
        joint_prim_path = self._field_text(f"display_scalar_joint_{display_index}_prim_path")
        if not joint_name and not joint_prim_path:
            return None
        if not joint_name:
            raise ValueError(
                f"display_scalar_joint_{display_index}_name is required when a scalar display prim path is set."
            )
        automatic = self._mode == _LINEAR_MODE and self._display_scalar_joint_types[display_index] == "prismatic"
        start, end = self._display_reference_line_xforms(display_index) if automatic else (None, None)
        return generator.build_display_joint_target_kwargs(
            root_link_path=root_link_path,
            joint_names=[joint_name],
            joint_type=self._display_scalar_joint_types[display_index],
            source=self._display_scalar_sources[display_index],
            actuator_index=display_index - 5,
            joint_prim_path=joint_prim_path or None,
            reference_line_start_xform=start,
            reference_line_end_xform=end,
            position_scale=1.0
            if automatic
            else self._float_or_float_list(f"display_scalar_joint_scale_{display_index}", default=1.0),
            position_offset=0.0
            if automatic
            else self._float_or_float_list(f"display_scalar_joint_offset_{display_index}", default=0.0),
        )

    def _display_pair_joint_target(
        self,
        *,
        generator: ParallelTransmissionUsdCfgGenerator,
        root_link_path: str,
        display_index: int,
    ) -> dict[str, Any] | None:
        joint_names = self._comma_separated_values(f"display_pair_joint_{display_index}_names")
        joint_0_path = self._field_text(f"display_pair_joint_{display_index}_0_prim_path")
        joint_1_path = self._field_text(f"display_pair_joint_{display_index}_1_prim_path")
        if not joint_names and not joint_0_path and not joint_1_path:
            return None
        if len(joint_names) != 2:
            raise ValueError(f"display_pair_joint_{display_index}_names must contain exactly two DOF names.")
        if not joint_0_path or not joint_1_path:
            raise ValueError(
                f"display_pair_joint_{display_index}_0_prim_path and display_pair_joint_{display_index}_1_prim_path "
                "are required when a 2D rod target is set."
            )
        reference_line_start_xform, reference_line_end_xform = self._display_reference_line_xforms(display_index)
        return generator.build_display_joint_target_kwargs(
            root_link_path=root_link_path,
            joint_names=joint_names,
            joint_type="revolute_pair",
            source=self._rod_pose_source(),
            actuator_index=display_index - 5,
            joint_prim_paths=[joint_0_path, joint_1_path],
            reference_line_start_xform=reference_line_start_xform,
            reference_line_end_xform=reference_line_end_xform,
            position_scale=self._float_or_float_list(f"display_pair_joint_scale_{display_index}", default=1.0),
            position_offset=self._float_or_float_list(f"display_pair_joint_offset_{display_index}", default=0.0),
        )

    @staticmethod
    def _validate_unique_display_joint_names(targets: list[dict[str, Any]]):
        seen: set[str] = set()
        for target in targets:
            for joint_name in target["joint_names"]:
                if joint_name in seen:
                    raise ValueError(f"Duplicate display joint name: {joint_name}")
                seen.add(joint_name)

    def _display_reference_line_xforms(self, display_index: int) -> tuple[str, str]:
        if self._mode == _LINEAR_MODE:
            return (
                self._required_text(f"base_anchor_{display_index}_xform"),
                self._required_text(f"linear_foot_anchor_{display_index}_xform"),
            )
        return (
            self._required_text(f"crank_pin_reference_{display_index}_xform"),
            self._required_text(f"rotary_foot_anchor_{display_index}_xform"),
        )

    def _display_drive_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any] | None:
        if not getattr(self, "_export_display_drives", False):
            return None
        targets = kwargs.get("display_joint_targets", [])
        if not targets:
            raise ValueError("Display-drive export is enabled, but no display joints are selected.")
        output_names = set(kwargs.get("output_joint_names") or [kwargs.get("output_joint_name")])
        result: dict[str, Any] = dict(joint_names_expr=[], stiffness={}, damping={}, effort_limit_sim={})
        for target in targets:
            kind = "prismatic" if target["joint_type"] == "prismatic" else "revolute"
            values = {}
            for field, parameter in (
                ("stiffness", "stiffness"),
                ("damping", "damping"),
                ("effort_limit", "effort_limit_sim"),
            ):
                value = float(self._required_text(f"display_drive_{kind}_{field}"))
                if not math.isfinite(value) or value < 0 or (field != "damping" and value == 0):
                    raise ValueError(
                        f"{kind.capitalize()} display {field} must be finite and "
                        f"{'non-negative' if field == 'damping' else 'positive'}."
                    )
                values[parameter] = value
            for name in target["joint_names"]:
                if name in output_names:
                    raise ValueError(f"Display drive '{name}' overlaps an effective output joint.")
                pattern = re.escape(name)
                if pattern in result["joint_names_expr"]:
                    raise ValueError(f"Duplicate display drive joint: {name}")
                result["joint_names_expr"].append(pattern)
                for parameter, value in values.items():
                    result[parameter][pattern] = value
        return result

    def _format_cfg_snippet(self, kwargs: dict[str, Any]) -> str:
        class_name = {
            _THREE_BAR_MODE: "LinearThreeBarRevoluteActuatorCfg",
            _FOUR_BAR_MODE: "LinearFourBarRevoluteActuatorCfg",
            _LINEAR_MODE: "DualLinearPitchRollActuatorCfg",
            _ROTARY_MODE: "DualRotaryCrankPitchRollActuatorCfg",
        }[self._mode]
        if self._mode in _LINEAR_LINKAGE_MODES:
            joint_names_expr = (
                '    joint_names_expr=[PARALLEL_TRANSMISSION_KWARGS.get("output_joint_name") or "output_joint"],\n'
            )
        else:
            joint_names_expr = (
                '    joint_names_expr=PARALLEL_TRANSMISSION_KWARGS.get("output_joint_names")\n'
                '    or ["pitch_joint", "roll_joint"],\n'
            )
        kwargs_text = pprint.pformat(kwargs, sort_dicts=False, width=120)
        display_target_import = (
            ", ParallelTransmissionDisplayJointTargetCfg" if "display_joint_targets" in kwargs else ""
        )
        drive_kwargs = self._display_drive_kwargs(kwargs)
        drive_import = "from isaaclab.actuators import ImplicitActuatorCfg\n" if drive_kwargs is not None else ""
        drive_text = ""
        if drive_kwargs is not None:
            drive_text = (
                "\n# Add this separate group to the asset's actuators dictionary for display tracking only.\n"
                "# Gains are user-selected starting values; verify tracking/stability at your simulation timestep.\n"
                "# This does not replace the effective output/transmission gains or modify the USD.\n"
                "PARALLEL_TRANSMISSION_DISPLAY_ACTUATOR_CFG = ImplicitActuatorCfg(\n"
                f"    **{pprint.pformat(drive_kwargs, sort_dicts=False, width=100)}\n"
                ")\n"
            )
        display_target_conversion = ""
        if "display_joint_targets" in kwargs:
            display_target_conversion = (
                'PARALLEL_TRANSMISSION_KWARGS["display_joint_targets"] = [\n'
                "    ParallelTransmissionDisplayJointTargetCfg(**target)\n"
                '    for target in PARALLEL_TRANSMISSION_KWARGS["display_joint_targets"]\n'
                "]\n\n"
            )
        warning_comments = "".join(f"# WARNING: {warning}\n" for warning in self._generation_warnings)
        if warning_comments:
            warning_comments += "\n"
        return (
            "# Generated by the Isaac Sim Parallel Transmission CFG extension.\n"
            f"{warning_comments}"
            f"from isaaclab_parallel_transmission.actuators import {class_name}{display_target_import}\n"
            f"{drive_import}\n"
            f"PARALLEL_TRANSMISSION_KWARGS = {kwargs_text}\n\n"
            f"{display_target_conversion}"
            "# Example asset config entry. Keep your own gains and limits beside these generated kwargs.\n"
            f"PARALLEL_TRANSMISSION_ACTUATOR_CFG = {class_name}(\n"
            f"{joint_names_expr}"
            "    **PARALLEL_TRANSMISSION_KWARGS,\n"
            ")\n"
            f"{drive_text}"
        )

    def _current_stage(self):
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("No USD stage is open.")
        return stage

    def _selected_prim_path(self) -> str:
        import omni.usd

        selection = omni.usd.get_context().get_selection().get_selected_prim_paths()
        if not selection:
            raise RuntimeError("No selected USD prim.")
        return str(selection[-1])

    def _output_path(self) -> Path:
        output_text = self._field_text("output_path") or "tmp/parallel_transmission_generated_cfg.py"
        output_path = Path(output_text)
        if not output_path.is_absolute():
            output_path = Path(os.getcwd()) / output_path
        return output_path

    def _kinematic_joint_order(self) -> list[str]:
        order = list(self._joint_order)
        if sorted(order) != ["pitch", "roll"]:
            raise ValueError("Joint order must contain exactly pitch and roll.")
        return order

    def _output_joint_names(self) -> list[str] | None:
        return self._paired_optional_text("pitch_output_joint_name", "roll_output_joint_name")

    def _paired_optional_text(self, first_key: str, second_key: str) -> list[str] | None:
        first = self._field_text(first_key)
        second = self._field_text(second_key)
        if not first and not second:
            return None
        if not first or not second:
            raise ValueError(f"Both {first_key} and {second_key} are required when either is set.")
        return [first, second]

    def _optional_float_pair(self, min_key: str, max_key: str) -> tuple[float, float] | None:
        lower = self._field_text(min_key)
        upper = self._field_text(max_key)
        if not lower and not upper:
            return None
        if not lower or not upper:
            raise ValueError(f"Both {min_key} and {max_key} are required when either is set.")
        return (float(lower), float(upper))

    def _joint_mapping(self, sign_key: str, offset_key: str, *, count: int) -> tuple[list[float], list[float]]:
        signs = self._required_float_values(sign_key, count=count)
        offsets = self._required_float_values(offset_key, count=count)
        if any(sign not in (-1.0, 1.0) for sign in signs):
            raise ValueError(f"{sign_key} values must be exactly -1.0 or 1.0.")
        if not all(math.isfinite(offset) for offset in offsets):
            raise ValueError(f"{offset_key} values must be finite.")
        return signs, offsets

    def _required_float_values(self, key: str, *, count: int) -> list[float]:
        values = self._comma_separated_values(key)
        if len(values) != count:
            raise ValueError(f"{key} must contain exactly {count} comma-separated value(s).")
        return [float(value) for value in values]

    def _optional_float_values(self, first_key: str, second_key: str) -> list[float] | None:
        first = self._field_text(first_key)
        second = self._field_text(second_key)
        if not first and not second:
            return None
        if not first or not second:
            raise ValueError(f"Both {first_key} and {second_key} are required when either is set.")
        return [float(first), float(second)]

    def _optional_float(self, key: str) -> float | None:
        text = self._field_text(key)
        return None if text == "" else float(text)

    def _float_or_float_list(self, key: str, *, default: float) -> float | list[float]:
        text = self._field_text(key)
        if text == "":
            return float(default)
        values = self._comma_separated_values(key)
        if len(values) == 1:
            return float(values[0])
        return [float(value) for value in values]

    def _comma_separated_values(self, key: str) -> list[str]:
        return [value.strip() for value in self._field_text(key).split(",") if value.strip()]

    def _required_text(self, key: str) -> str:
        text = self._field_text(key)
        if not text:
            raise ValueError(f"Required field is empty: {key}")
        return text

    def _field_text(self, key: str) -> str:
        return self._fields[key].model.get_value_as_string().strip()

    def _set_field_text(self, key: str, value: str):
        self._fields[key].model.set_value(value)

    @staticmethod
    def _format_config_float(value: float) -> str:
        return f"{value:.17g}"

    @staticmethod
    def _format_label_float(value: float) -> str:
        return f"{value:.6g}"

    def _set_status(self, text: str):
        self._status_label.text = text
        carb.log_info(f"[{_WINDOW_TITLE}] {text}")

    def _set_generation_status(self, text: str):
        if not self._generation_warnings:
            self._set_status(text)
            return

        warning_text = "\n".join(f"Warning: {warning}" for warning in self._generation_warnings)
        self._status_label.text = f"{text}\n{warning_text}"
        carb.log_info(f"[{_WINDOW_TITLE}] {text}")
        for warning in self._generation_warnings:
            carb.log_warn(f"[{_WINDOW_TITLE}] {warning}")

    def _set_error(self, exc: Exception):
        message = f"Error: {exc}"
        self._status_label.text = message
        carb.log_error(f"[{_WINDOW_TITLE}] {message}")
