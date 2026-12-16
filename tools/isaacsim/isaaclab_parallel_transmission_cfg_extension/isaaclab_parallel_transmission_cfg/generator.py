# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""USD-stage parser for ankle parallel-transmission actuator configs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_AXES = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}
_EPS = 1.0e-12
_DISPLAY_REVOLUTE_PAIR_MIN_DIRECTIONAL_LEVERAGE = 5.0e-2
_DISPLAY_CLOSURE_TOLERANCE = 1.0e-4  # metres


@dataclass(frozen=True)
class LinkPrimPaths:
    """Link-name to USD-prim-path mapping from the target articulation."""

    paths_by_name: Mapping[str, str]

    def get(self, link_name: str) -> str:
        try:
            return self.paths_by_name[link_name]
        except KeyError as exc:
            raise KeyError(f"Link '{link_name}' was not found in the articulation link map.") from exc


class ParallelTransmissionUsdCfgGenerator:
    """Build numeric parallel-transmission actuator cfg kwargs from a USD stage."""

    def __init__(self, stage: Any):
        self._stage = stage
        self._xform_cache = None
        self._rigid_world_basis_cache: dict[str, list[list[float]]] = {}
        self._generation_warnings: list[str] = []
        self._linear_display_calibrations: dict[str, dict[str, Any]] = {}
        self._joint_graph = None

    @property
    def generation_warnings(self) -> tuple[str, ...]:
        """Warnings found while resolving the current USD geometry."""

        return tuple(self._generation_warnings)

    @property
    def display_calibration_summary(self) -> tuple[str, ...]:
        """Human-readable calibration and sampled USD-FK diagnostics, not runtime cfg fields."""

        lines = []
        for path, calibration in self._linear_display_calibrations.items():
            direction = "extends" if calibration["scale"] > 0 else "retracts"
            lines.append(
                f"Display {path}: positive USD motion {direction}; scale={calibration['scale']:+g}, "
                f"offset={calibration['offset']:.9g} m; reference length={calibration['length']:.9g} m, "
                f"reference coordinate={calibration['coordinate']:.9g} m."
            )
            if calibration["samples"]:
                lines.append(
                    f"  USD FK: {calibration['samples']} sampled poses; "
                    f"max closure error={calibration['max_error'] * 1000:.6g} mm; "
                    f"sampled stroke=[{calibration['min_position']:.9g}, "
                    f"{calibration['max_position']:.9g}] m. Not a continuous feasibility proof."
                )
        return tuple(lines)

    def build_linear_three_bar_kwargs(
        self,
        *,
        transmission_root_link: str,
        output_link_name: str,
        link_prim_paths: LinkPrimPaths | Mapping[str, str],
        output_joint_prim_path: str,
        actuator_mount_xform: str,
        output_pivot_xform: str,
        driven_pin_home_xform: str,
        output_pin_home_xform: str,
        output_joint_name: str | None = None,
    ) -> dict[str, Any]:
        """Return kwargs for ``LinearThreeBarRevoluteActuatorCfg``."""

        kwargs = self._build_linear_linkage_common_kwargs(
            transmission_root_link=transmission_root_link,
            output_link_name=output_link_name,
            link_prim_paths=link_prim_paths,
            output_joint_prim_path=output_joint_prim_path,
            actuator_mount_xform=actuator_mount_xform,
            output_pivot_xform=output_pivot_xform,
            driven_pin_home_xform=driven_pin_home_xform,
            output_pin_home_xform=output_pin_home_xform,
            output_joint_name=output_joint_name,
        )
        axis = kwargs["joint_axis"]
        pivot = kwargs["output_pivot"]
        self._validate_planar_vectors(
            axis,
            {
                "driven bell-crank arm": self._subtract(kwargs["driven_pin_home"], pivot),
                "output bell-crank arm": self._subtract(kwargs["output_pin_home"], pivot),
            },
        )
        return kwargs

    def build_linear_four_bar_kwargs(
        self,
        *,
        transmission_root_link: str,
        output_link_name: str,
        link_prim_paths: LinkPrimPaths | Mapping[str, str],
        output_joint_prim_path: str,
        actuator_mount_xform: str,
        input_pivot_xform: str,
        output_pivot_xform: str,
        driven_pin_home_xform: str,
        output_pin_home_xform: str,
        output_joint_name: str | None = None,
    ) -> dict[str, Any]:
        """Return kwargs for ``LinearFourBarRevoluteActuatorCfg``."""

        kwargs = self._build_linear_linkage_common_kwargs(
            transmission_root_link=transmission_root_link,
            output_link_name=output_link_name,
            link_prim_paths=link_prim_paths,
            output_joint_prim_path=output_joint_prim_path,
            actuator_mount_xform=actuator_mount_xform,
            output_pivot_xform=output_pivot_xform,
            driven_pin_home_xform=driven_pin_home_xform,
            output_pin_home_xform=output_pin_home_xform,
            output_joint_name=output_joint_name,
        )
        root_path = self._link_paths(link_prim_paths).get(transmission_root_link)
        input_pivot = self._local_position(root_path, input_pivot_xform)
        kwargs.update({"input_pivot": input_pivot, "input_pivot_xform": input_pivot_xform})

        output_pivot = kwargs["output_pivot"]
        driven_pin = kwargs["driven_pin_home"]
        output_pin = kwargs["output_pin_home"]
        vectors = {
            "input rocker": self._subtract(driven_pin, input_pivot),
            "coupler": self._subtract(output_pin, driven_pin),
            "output rocker": self._subtract(output_pin, output_pivot),
            "fixed link": self._subtract(output_pivot, input_pivot),
        }
        self._validate_planar_vectors(kwargs["joint_axis"], vectors)
        self._validate_four_bar_home_branch(input_pivot, driven_pin, output_pin)
        return kwargs

    def calculate_linear_linkage_zero_length(
        self,
        *,
        root_link_path: str,
        actuator_mount_xform: str,
        driven_pin_home_xform: str,
    ) -> float:
        """Return the Type 1 actuator length in the current authored zero pose."""

        actuator_mount = self._local_position(root_link_path, actuator_mount_xform)
        driven_pin = self._local_position(root_link_path, driven_pin_home_xform)
        return self._norm(self._subtract(driven_pin, actuator_mount))

    def discover_output_joint_path(self, *, root_link_path: str, output_link_path: str) -> str:
        """Find the single revolute joint connecting the Type 1 root and output links."""

        candidates = []
        for joint_path, body0_path, body1_path in self._iter_revolute_joint_connections():
            if {body0_path, body1_path} == {root_link_path, output_link_path}:
                candidates.append(joint_path)
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one revolute joint between '{root_link_path}' and "
                f"'{output_link_path}', found {len(candidates)}."
            )
        return candidates[0]

    def read_revolute_joint_limits(self, joint_prim_path: str, *, allow_unbounded: bool = False) -> tuple[float, float]:
        """Return revolute limits in Isaac joint radians.

        USD authors ``UsdPhysics.RevoluteJoint`` limits in degrees. Both
        endpoints must be explicitly authored and finite before they can be
        copied into an actuator model working range. ``allow_unbounded`` preserves
        unauthored endpoints as infinities for automatic loading and custom-range validation.
        """

        joint = self._revolute_joint(joint_prim_path)
        lower_attr = joint.GetLowerLimitAttr()
        upper_attr = joint.GetUpperLimitAttr()
        authored = (lower_attr.HasAuthoredValueOpinion(), upper_attr.HasAuthoredValueOpinion())
        if not allow_unbounded and not all(authored):
            raise ValueError(
                f"Revolute joint '{joint_prim_path}' must author both lowerLimit and upperLimit "
                "before they can be loaded into the actuator config."
            )

        lower_value = lower_attr.Get() if authored[0] else -math.inf
        upper_value = upper_attr.Get() if authored[1] else math.inf
        if lower_value is None or upper_value is None:
            raise ValueError(f"Revolute joint '{joint_prim_path}' has an authored limit that cannot be resolved.")
        lower_degrees = float(lower_value)
        upper_degrees = float(upper_value)
        if math.isnan(lower_degrees) or math.isnan(upper_degrees):
            raise ValueError(f"Revolute joint '{joint_prim_path}' limits must not be NaN.")
        if not allow_unbounded and (not math.isfinite(lower_degrees) or not math.isfinite(upper_degrees)):
            raise ValueError(
                f"Revolute joint '{joint_prim_path}' must have finite authored limits; "
                "explicit range loading and display calibration require two bounded endpoints."
            )
        if lower_degrees > upper_degrees:
            raise ValueError(
                f"Revolute joint '{joint_prim_path}' has lowerLimit {lower_degrees} greater than "
                f"upperLimit {upper_degrees}."
            )
        return math.radians(lower_degrees), math.radians(upper_degrees)

    @staticmethod
    def convert_isaac_joint_limits_to_model(
        isaac_limits: Sequence[float], *, joint_sign: float, joint_position_offset: float
    ) -> tuple[float, float]:
        """Map two Isaac-coordinate limit endpoints into sorted model coordinates."""

        if len(isaac_limits) != 2:
            raise ValueError("isaac_limits must contain exactly lower and upper endpoints.")
        sign = float(joint_sign)
        offset = float(joint_position_offset)
        if sign not in (-1.0, 1.0):
            raise ValueError("joint_sign must be exactly -1.0 or 1.0.")
        if not math.isfinite(offset):
            raise ValueError("joint_position_offset must be finite.")
        lower, upper = (float(value) for value in isaac_limits)
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError("Isaac joint limits must be finite before conversion to a model working range.")
        if lower > upper:
            raise ValueError("Isaac joint lower limit must not exceed its upper limit.")
        model_endpoints = (sign * lower + offset, sign * upper + offset)
        return min(model_endpoints), max(model_endpoints)

    def resolve_output_joint_limits(
        self,
        joint_prim_path: str,
        *,
        joint_sign: float,
        joint_position_offset: float,
        custom_limits: Sequence[float] | None = None,
    ) -> tuple[float, float] | None:
        """Derive a finite model range from USD, or validate an explicit narrower range."""

        # Validate the mapping even when one or both USD endpoints are unbounded.
        self.convert_isaac_joint_limits_to_model(
            (0.0, 0.0), joint_sign=joint_sign, joint_position_offset=joint_position_offset
        )
        isaac_limits = self.read_revolute_joint_limits(joint_prim_path, allow_unbounded=True)
        usd_limits = tuple(sorted(joint_sign * value + joint_position_offset for value in isaac_limits))
        if custom_limits is None:
            if all(math.isfinite(value) for value in usd_limits):
                return usd_limits
            self._generation_warnings.append(
                f"Output joint '{joint_prim_path}' has missing or unbounded USD endpoints; "
                "the model limit is omitted and USD hard limits are preserved. "
                "Select a finite custom range to enable a bounded working range."
            )
            return None

        if len(custom_limits) != 2 or not all(math.isfinite(value) for value in custom_limits):
            raise ValueError("Custom output limits must contain two finite model-coordinate endpoints.")
        lower, upper = (float(value) for value in custom_limits)
        if lower > upper:
            raise ValueError("Custom output lower limit must not exceed its upper limit.")
        if lower < usd_limits[0] - 1.0e-9 or upper > usd_limits[1] + 1.0e-9:
            raise ValueError(
                f"Custom output limits {(lower, upper)} exceed the USD limits {usd_limits} "
                f"for '{joint_prim_path}' in model coordinates. Use USD automatic limits or a narrower range."
            )
        return lower, upper

    def validate_linear_linkage_limits(self, kwargs: Mapping[str, Any]) -> None:
        """Sample a finite Type 1 range for closure and scalar rotary-display feasibility.

        This is an export diagnostic, not a continuous feasibility proof or a replacement
        for the actuator's runtime singularity and display-IK guards.
        """

        linear_targets = self._linear_display_targets(kwargs)
        limits = kwargs.get("output_joint_limit")
        if limits is None and not linear_targets:
            return
        axis = self._normalize(kwargs["joint_axis"])
        origin, mount = kwargs["output_pivot"], kwargs["actuator_mount"]
        driven_home, output_home = kwargs["driven_pin_home"], kwargs["output_pin_home"]
        pivot = kwargs.get("input_pivot", origin)
        output_arm = self._subtract(output_home, origin)
        targets = [
            target
            for target in kwargs.get("display_joint_targets", [])
            if target["source"] in ("linear_rod_pose", "input_rocker_pose", "coupler_rod_pose")
        ]
        four_bar = "input_pivot" in kwargs
        if four_bar:
            input_length = self._norm(self._subtract(driven_home, pivot))
            coupler_length = self._norm(self._subtract(driven_home, output_home))
            branch = math.copysign(
                1.0,
                self._dot(self._subtract(driven_home, pivot), self._cross(axis, self._subtract(output_home, pivot))),
            )
        offset, sign = kwargs["joint_position_offset"], kwargs["joint_sign"]
        samples = self._display_sample_range(limits, offset, count=101)
        for q_model in samples:
            angle = (q_model - offset) / sign
            commands = {kwargs["output_joint_prim_path"]: angle} if "output_joint_prim_path" in kwargs else {}
            output = [a + b for a, b in zip(origin, self._rotate_about_axis(output_arm, axis, angle))]
            context = f"at model output {q_model:.9g} rad (Isaac {angle:.9g} rad)"
            if four_bar:
                center = self._subtract(output, pivot)
                distance = self._norm(center)
                if distance <= _EPS:
                    raise ValueError(f"Type 1 four-bar closure is singular {context}.")
                direction = [value / distance for value in center]
                projection = (input_length**2 - coupler_length**2 + distance**2) / (2.0 * distance)
                height_squared = input_length**2 - projection**2
                if height_squared <= _EPS:
                    raise ValueError(f"Type 1 four-bar closure is unreachable or at a toggle {context}.")
                tangent = self._normalize(self._cross(axis, direction))
                driven = [
                    pivot[index] + projection * direction[index] + branch * math.sqrt(height_squared) * tangent[index]
                    for index in range(3)
                ]
                denominator = self._dot(
                    self._subtract(driven, output), self._cross(axis, self._subtract(driven, pivot))
                )
                if abs(denominator) < kwargs.get("constraint_denominator_min", 1.0e-6):
                    raise ValueError(f"Type 1 four-bar closure denominator is below its threshold {context}.")
            else:
                driven = [
                    a + b
                    for a, b in zip(origin, self._rotate_about_axis(self._subtract(driven_home, origin), axis, angle))
                ]
            for target in targets:
                start = {"linear_rod_pose": mount, "input_rocker_pose": pivot, "coupler_rod_pose": output}[
                    target["source"]
                ]
                line = self._subtract(driven, start)
                display_axis = self._normalize(target["joint_axes"][0])
                reference = self._subtract(target["reference_line_end"], target["reference_line_start"])
                projected = [
                    [vector[index] - self._dot(vector, display_axis) * display_axis[index] for index in range(3)]
                    for vector in (reference, line)
                ]
                if any(self._norm(vector) <= _EPS for vector in projected):
                    raise ValueError(
                        f"Type 1 display {target['joint_names']} has a degenerate rod direction {context}."
                    )
                raw_angle = math.atan2(self._dot(display_axis, self._cross(*projected)), self._dot(*projected))
                if target["source"] == "coupler_rod_pose":
                    raw_angle -= self._dot(display_axis, axis) * angle
                scale = target.get("position_scale", 1.0)
                display_offset = target.get("position_offset", 0.0)
                scale = scale[0] if isinstance(scale, (list, tuple)) else scale
                display_offset = display_offset[0] if isinstance(display_offset, (list, tuple)) else display_offset
                lower, upper = sorted((value - display_offset) / scale for value in target["joint_position_limits"][0])
                # A display may use any equivalent angle in its authored range, including mirrored scales.
                first_turn = math.ceil((lower - raw_angle - 1.0e-8) / math.tau)
                last_turn = math.floor((upper - raw_angle + 1.0e-8) / math.tau)
                if first_turn > last_turn:
                    raise ValueError(
                        f"Type 1 display {target['joint_names']} cannot fit its USD limits "
                        f"{target['joint_position_limits'][0]} {context} "
                        f"(principal display angle {scale * raw_angle + display_offset:.9g} rad). "
                        "Narrow the output range or correct the display calibration."
                    )
                if "joint_prim_path" in target:
                    turn = min(last_turn, max(first_turn, round(-raw_angle / math.tau)))
                    commands[target["joint_prim_path"]] = scale * (raw_angle + turn * math.tau) + display_offset
            for target in linear_targets:
                self._check_linear_display_pose(target, mount, driven, commands, context)

    def _linear_display_targets(self, kwargs: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        targets = [
            target
            for target in kwargs.get("display_joint_targets", [])
            if target.get("joint_prim_path") in self._linear_display_calibrations
        ]
        for target in targets:
            self._linear_display_calibrations[target["joint_prim_path"]].update(
                samples=0, max_error=0.0, min_position=math.inf, max_position=-math.inf
            )
        return targets

    def _display_sample_range(self, limits: Sequence[float] | None, home: float, *, count: int) -> list[float]:
        if limits is None:
            self._generation_warnings.append(
                "A finite output working range is unavailable: display motion is checked only at home +/- 0.05 rad. "
                "Select finite custom output limits for a range-wide sampled check."
            )
            return [home - 0.05, home, home + 0.05]
        samples = [limits[0] + (limits[1] - limits[0]) * index / (count - 1) for index in range(count)]
        if limits[0] <= home <= limits[1]:
            samples.append(home)
        return sorted(set(samples))

    def validate_dual_linear_display_limits(self, kwargs: Mapping[str, Any]) -> None:
        """Check independent and combined pitch/roll samples against USD stroke and actual display-chain FK."""

        targets = self._linear_display_targets(kwargs)
        if not targets:
            return
        ranges = [
            self._display_sample_range(kwargs.get(motion + "_limit"), offset, count=21)
            for motion, offset in zip(("pitch", "roll"), kwargs["joint_position_offset"])
        ]
        home_points = [
            [
                kwargs["foot_frame_position"][row]
                + sum(kwargs["foot_frame_orientation"][row][column] * point[column] for column in range(3))
                for row in range(3)
            ]
            for point in kwargs["foot_anchors"]
        ]
        for pitch in ranges[0]:
            for roll in ranges[1]:
                angles = {
                    motion: (value - offset) / sign
                    for motion, value, sign, offset in zip(
                        ("pitch", "roll"), (pitch, roll), kwargs["joint_sign"], kwargs["joint_position_offset"]
                    )
                }
                commands = dict(zip(kwargs["output_joint_prim_paths"], (angles["pitch"], angles["roll"])))
                points = []
                for home in home_points:
                    point = home
                    # Space-frame product of exponentials: the downstream home transform acts first.
                    for motion, axis, pivot in reversed(
                        list(zip(kwargs["kinematic_joint_order"], kwargs["joint_axes"], kwargs["joint_positions"]))
                    ):
                        rotated = self._rotate_about_axis(
                            self._subtract(point, pivot), self._normalize(axis), angles[motion]
                        )
                        point = [a + b for a, b in zip(pivot, rotated)]
                    points.append(point)
                context = f"at model pitch={pitch:.9g}, roll={roll:.9g} rad"
                for target in kwargs.get("display_joint_targets", []):
                    if target["joint_type"] == "revolute_pair":
                        index = target["actuator_index"]
                        direction = self._subtract(points[index], kwargs["base_anchors"][index])
                        positions = self._display_pair_positions(target, direction, context)
                        commands.update(zip(target["joint_prim_paths"], positions))
                for target in targets:
                    index = target["actuator_index"]
                    self._check_linear_display_pose(
                        target, kwargs["base_anchors"][index], points[index], commands, context
                    )

    def _display_pair_positions(
        self, target: Mapping[str, Any], direction: Sequence[float], context: str
    ) -> list[float]:
        """Solve bounded serial 2R commands; endpoint verification itself uses independent USD joint-frame FK."""

        first, second = [self._normalize(axis) for axis in target["joint_axes"]]
        reference = self._normalize(self._subtract(target["reference_line_end"], target["reference_line_start"]))
        direction = self._normalize(direction)
        cosine, sine = self._display_revolute_pair_coefficients(
            joint_axes=[first, second],
            reference_line_start=target["reference_line_start"],
            reference_line_end=target["reference_line_end"],
        )
        amplitude = math.hypot(cosine, sine)
        constant = self._dot(first, second) * self._dot(reference, second)
        argument = (self._dot(first, direction) - constant) / max(amplitude, _EPS)
        scales = target.get("position_scale", 1.0)
        offsets = target.get("position_offset", 0.0)
        scales = scales if isinstance(scales, (tuple, list)) else [scales] * 2
        offsets = offsets if isinstance(offsets, (tuple, list)) else [offsets] * 2
        candidates = []
        if amplitude > _EPS and abs(argument) <= 1.0 + 1.0e-6:
            alpha, phase = math.acos(max(-1.0, min(1.0, argument))), math.atan2(sine, cosine)
            for q1 in (phase + alpha, phase - alpha):
                if abs(-cosine * math.sin(q1) + sine * math.cos(q1)) <= 1.0e-6:
                    continue
                source = self._rotate_about_axis(reference, second, q1)
                source = [v - self._dot(source, first) * axis for v, axis in zip(source, first)]
                destination = [v - self._dot(direction, first) * axis for v, axis in zip(direction, first)]
                if min(self._norm(source), self._norm(destination)) <= 1.0e-6:
                    continue
                q0 = math.atan2(self._dot(first, self._cross(source, destination)), self._dot(source, destination))
                positions = []
                for raw, scale, offset, limits in zip((q0, q1), scales, offsets, target["joint_position_limits"]):
                    lower, upper = sorted((value - offset) / scale for value in limits)
                    lower, upper = max(lower, -math.pi), min(upper, math.pi)
                    minimum = math.ceil((lower - raw - 1.0e-6) / math.tau)
                    maximum = math.floor((upper - raw + 1.0e-6) / math.tau)
                    if minimum > maximum:
                        break
                    turn = min(maximum, max(minimum, round(-raw / math.tau)))
                    positions.append(scale * (raw + turn * math.tau) + offset)
                if len(positions) == 2:
                    candidates.append(positions)
        if not candidates:
            raise ValueError(
                f"Display {target['joint_names']} has no non-singular in-limit rod solution {context}. "
                "Check display axes/markers or narrow the output working range."
            )
        return min(candidates, key=lambda values: sum(value * value for value in values))

    @classmethod
    def _rotate_about_axis(cls, vector: Sequence[float], axis: Sequence[float], angle: float) -> list[float]:
        cosine, sine = math.cos(angle), math.sin(angle)
        cross, projection = cls._cross(axis, vector), cls._dot(axis, vector)
        return [
            cosine * vector[index] + sine * cross[index] + (1.0 - cosine) * projection * axis[index]
            for index in range(3)
        ]

    def build_dual_linear_kwargs(
        self,
        *,
        transmission_root_link: str,
        foot_link_name: str,
        link_prim_paths: LinkPrimPaths | Mapping[str, str],
        output_joint_prim_paths: Mapping[str, str] | Sequence[str],
        base_anchor_5_xform: str,
        base_anchor_6_xform: str,
        foot_anchor_5_xform: str,
        foot_anchor_6_xform: str,
        kinematic_joint_order: Sequence[str] = ("pitch", "roll"),
        output_joint_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return kwargs for ``DualLinearPitchRollActuatorCfg``."""

        link_paths = self._link_paths(link_prim_paths)
        root_path = link_paths.get(transmission_root_link)
        foot_path = link_paths.get(foot_link_name)
        common_kwargs = self._build_common_kwargs(
            transmission_root_link=transmission_root_link,
            foot_link_name=foot_link_name,
            root_link_path=root_path,
            foot_link_path=foot_path,
            output_joint_prim_paths=output_joint_prim_paths,
            kinematic_joint_order=kinematic_joint_order,
            output_joint_names=output_joint_names,
        )
        return {
            **common_kwargs,
            "base_anchors": [
                self._local_position(root_path, base_anchor_5_xform),
                self._local_position(root_path, base_anchor_6_xform),
            ],
            "foot_anchors": [
                self._local_position(foot_path, foot_anchor_5_xform),
                self._local_position(foot_path, foot_anchor_6_xform),
            ],
            "base_anchor_5_xform": base_anchor_5_xform,
            "base_anchor_6_xform": base_anchor_6_xform,
            "foot_anchor_5_xform": foot_anchor_5_xform,
            "foot_anchor_6_xform": foot_anchor_6_xform,
        }

    def _build_linear_linkage_common_kwargs(
        self,
        *,
        transmission_root_link: str,
        output_link_name: str,
        link_prim_paths: LinkPrimPaths | Mapping[str, str],
        output_joint_prim_path: str,
        actuator_mount_xform: str,
        output_pivot_xform: str,
        driven_pin_home_xform: str,
        output_pin_home_xform: str,
        output_joint_name: str | None,
    ) -> dict[str, Any]:
        link_paths = self._link_paths(link_prim_paths)
        root_path = link_paths.get(transmission_root_link)
        output_path = link_paths.get(output_link_name)
        joint_axis, joint_origin = self._parse_single_revolute_joint(
            root_link_path=root_path,
            output_link_path=output_path,
            joint_prim_path=output_joint_prim_path,
        )
        output_pivot = self._local_position(root_path, output_pivot_xform)
        self._validate_point_on_axis(
            point=output_pivot,
            axis_origin=joint_origin,
            axis=joint_axis,
            name="output_pivot_xform",
        )
        return {
            "transmission_root_link": transmission_root_link,
            "output_link_name": output_link_name,
            "output_joint_name": output_joint_name,
            "output_joint_prim_path": output_joint_prim_path,
            "joint_axis": joint_axis,
            "output_pivot": output_pivot,
            "actuator_mount": self._local_position(root_path, actuator_mount_xform),
            "driven_pin_home": self._local_position(root_path, driven_pin_home_xform),
            "output_pin_home": self._local_position(root_path, output_pin_home_xform),
            "actuator_mount_xform": actuator_mount_xform,
            "output_pivot_xform": output_pivot_xform,
            "driven_pin_home_xform": driven_pin_home_xform,
            "output_pin_home_xform": output_pin_home_xform,
        }

    def calculate_dual_linear_zero_lengths(
        self,
        *,
        root_link_path: str,
        foot_link_path: str,
        base_anchor_xforms: Sequence[str],
        foot_anchor_xforms: Sequence[str],
    ) -> list[float]:
        """Return Type 2 actuator lengths in the current authored zero pose."""

        if len(base_anchor_xforms) != len(foot_anchor_xforms):
            raise ValueError("base_anchor_xforms and foot_anchor_xforms must have the same length.")
        if len(base_anchor_xforms) != 2:
            raise ValueError("Expected exactly two base anchors and two foot anchors.")

        self._prim(root_link_path)
        self._prim(foot_link_path)
        base_anchors = [self._local_position(root_link_path, path) for path in base_anchor_xforms]
        foot_anchors = [self._local_position(root_link_path, path) for path in foot_anchor_xforms]
        return [
            math.sqrt(sum((foot[index] - base[index]) ** 2 for index in range(3)))
            for base, foot in zip(base_anchors, foot_anchors)
        ]

    def build_dual_rotary_crank_kwargs(
        self,
        *,
        transmission_root_link: str,
        foot_link_name: str,
        link_prim_paths: LinkPrimPaths | Mapping[str, str],
        output_joint_prim_paths: Mapping[str, str] | Sequence[str],
        foot_anchor_5_xform: str,
        foot_anchor_6_xform: str,
        motor_center_5_xform: str,
        motor_center_6_xform: str,
        crank_frame_5_xform: str,
        crank_frame_6_xform: str,
        crank_pin_reference_5_xform: str,
        crank_pin_reference_6_xform: str,
        kinematic_joint_order: Sequence[str] = ("pitch", "roll"),
        output_joint_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return kwargs for ``DualRotaryCrankPitchRollActuatorCfg``."""

        link_paths = self._link_paths(link_prim_paths)
        root_path = link_paths.get(transmission_root_link)
        foot_path = link_paths.get(foot_link_name)
        foot_anchor_xforms = [foot_anchor_5_xform, foot_anchor_6_xform]
        motor_center_xforms = [motor_center_5_xform, motor_center_6_xform]
        crank_frame_xforms = [crank_frame_5_xform, crank_frame_6_xform]
        crank_pin_xforms = [crank_pin_reference_5_xform, crank_pin_reference_6_xform]

        foot_anchors = [self._local_position(foot_path, path) for path in foot_anchor_xforms]
        motor_centers = [self._local_position(root_path, path) for path in motor_center_xforms]
        crank_pin_references = [self._local_position(root_path, path) for path in crank_pin_xforms]
        crank_y_axes = [self._local_direction(root_path, path, (0.0, 1.0, 0.0)) for path in crank_frame_xforms]
        crank_z_axes = [self._local_direction(root_path, path, (0.0, 0.0, 1.0)) for path in crank_frame_xforms]
        root_frame_foot_anchors = [self._local_position(root_path, path) for path in foot_anchor_xforms]
        crank_radius, motor_phase_offset, rod_length, branch_sign = self._derive_crank_calibration(
            motor_centers=motor_centers,
            crank_pin_references=crank_pin_references,
            crank_y_axes=crank_y_axes,
            crank_z_axes=crank_z_axes,
            root_frame_foot_anchors=root_frame_foot_anchors,
        )

        common_kwargs = self._build_common_kwargs(
            transmission_root_link=transmission_root_link,
            foot_link_name=foot_link_name,
            root_link_path=root_path,
            foot_link_path=foot_path,
            output_joint_prim_paths=output_joint_prim_paths,
            kinematic_joint_order=kinematic_joint_order,
            output_joint_names=output_joint_names,
        )
        return {
            **common_kwargs,
            "foot_anchors": foot_anchors,
            "motor_centers": motor_centers,
            "crank_y_axes": crank_y_axes,
            "crank_z_axes": crank_z_axes,
            "crank_radius": crank_radius,
            "rod_length": rod_length,
            "motor_phase_offset": motor_phase_offset,
            "branch_sign": branch_sign,
            "foot_anchor_5_xform": foot_anchor_5_xform,
            "foot_anchor_6_xform": foot_anchor_6_xform,
            "motor_center_5_xform": motor_center_5_xform,
            "motor_center_6_xform": motor_center_6_xform,
            "crank_frame_5_xform": crank_frame_5_xform,
            "crank_frame_6_xform": crank_frame_6_xform,
            "crank_pin_reference_5_xform": crank_pin_reference_5_xform,
            "crank_pin_reference_6_xform": crank_pin_reference_6_xform,
        }

    def build_display_joint_target_kwargs(
        self,
        *,
        root_link_path: str,
        joint_names: Sequence[str],
        joint_type: str,
        source: str,
        actuator_index: int,
        joint_prim_path: str | None = None,
        joint_prim_paths: Sequence[str] | None = None,
        reference_line_start_xform: str | None = None,
        reference_line_end_xform: str | None = None,
        position_scale: float | Sequence[float] = 1.0,
        position_offset: float | Sequence[float] = 0.0,
        output_link_path: str | None = None,
    ) -> dict[str, Any]:
        """Return kwargs for one ``ParallelTransmissionDisplayJointTargetCfg``.

        This helper remains Isaac Lab independent: it only resolves USD marker prims into numeric vectors that the
        actuator config can consume later.

        Type 1 rod-pose targets use one revolute joint. Its parent is resolved from the root for A/P,
        or ``output_link_path`` for C, including fixed attachments and reversed USD body order. The
        existing linkage markers describe the rod in the authored physical output-joint zero pose;
        both USD joint frames convert that direction to visual DOF zero automatically.

        Linear prismatic targets require a USD joint and the existing actuator endpoint markers.
        Their scale/offset are always derived together, replacing any supplied manual values.
        """

        kwargs: dict[str, Any] = {
            "joint_names": list(joint_names),
            "joint_type": joint_type,
            "source": source,
            "actuator_index": int(actuator_index),
            "position_scale": self._float_or_list(position_scale),
            "position_offset": self._float_or_list(position_offset),
        }
        if joint_type == "revolute_pair":
            if joint_prim_path:
                raise ValueError("revolute_pair display targets use joint_prim_paths, not joint_prim_path.")
            if joint_prim_paths is None or len(joint_prim_paths) != 2:
                raise ValueError("revolute_pair display targets require exactly two joint_prim_paths.")
            if len(joint_names) != 2:
                raise ValueError("revolute_pair display targets require exactly two joint_names.")
            if reference_line_start_xform is None or reference_line_end_xform is None:
                raise ValueError("revolute_pair display targets require reference line start and end Xforms.")
            joint_axes = self._parse_display_revolute_pair_axes(
                reference_prim_path=root_link_path,
                joint_prim_paths=joint_prim_paths,
            )
            reference_line_start = self._local_position(root_link_path, reference_line_start_xform)
            reference_line_end = self._local_position(root_link_path, reference_line_end_xform)
            kwargs["joint_prim_paths"] = list(joint_prim_paths)
            kwargs["joint_axes"] = joint_axes
            kwargs["reference_line_start"] = reference_line_start
            kwargs["reference_line_end"] = reference_line_end
            kwargs["joint_position_limits"] = [
                list(self.read_revolute_joint_limits(joint_prim_path)) for joint_prim_path in joint_prim_paths
            ]
            self._warn_display_revolute_pair_geometry(kwargs)
        else:
            if (reference_line_start_xform is None) != (reference_line_end_xform is None):
                raise ValueError("Display targets require both reference line start and end Xforms when either is set.")
            if joint_prim_paths is not None:
                raise ValueError("Scalar display targets use joint_prim_path, not joint_prim_paths.")
            if joint_prim_path:
                kwargs["joint_prim_path"] = joint_prim_path
            if joint_type == "prismatic" and (
                source == "linear_length" or (source == "actuator_position" and reference_line_start_xform is not None)
            ):
                if len(joint_names) != 1 or not joint_prim_path:
                    raise ValueError("A linear prismatic display requires one DOF name and a joint prim path.")
                if reference_line_start_xform is None or reference_line_end_xform is None:
                    raise ValueError("A linear prismatic display requires the existing actuator endpoint markers.")
                calibration = self._calibrate_linear_display(
                    root_link_path, joint_prim_path, reference_line_start_xform, reference_line_end_xform
                )
                kwargs["position_scale"] = calibration["scale"]
                kwargs["position_offset"] = calibration["offset"]
            elif joint_type == "revolute" and joint_prim_path:
                self._revolute_joint(joint_prim_path)
            if source in ("linear_rod_pose", "input_rocker_pose", "coupler_rod_pose"):
                if joint_type != "revolute":
                    raise ValueError("Type 1 rod-pose targets require a scalar revolute joint.")
                if len(joint_names) != 1:
                    raise ValueError("Type 1 rod-pose targets require exactly one joint name.")
                if not joint_prim_path:
                    raise ValueError("Type 1 rod-pose targets require joint_prim_path.")
                if source == "coupler_rod_pose" and not output_link_path:
                    raise ValueError("Type 1 coupler-rod targets require output_link_path.")
                if reference_line_start_xform is None or reference_line_end_xform is None:
                    raise ValueError("Type 1 rod-pose targets require the existing linkage start and end markers.")
                start = self._local_position(root_link_path, reference_line_start_xform)
                end = self._local_position(root_link_path, reference_line_end_xform)
                axis, zero_line = self._type1_display_joint_reference(
                    reference_prim_path=root_link_path,
                    joint_prim_path=joint_prim_path,
                    motion_reference_path=output_link_path if source == "coupler_rod_pose" else root_link_path,
                    home_line=self._subtract(end, start),
                )
                end = [start[index] + zero_line[index] for index in range(3)]
                if any(not math.isfinite(value) for vector in (axis, start, end) for value in vector):
                    raise ValueError("Type 1 display axis and reference line must contain finite values.")
                self._validate_planar_vectors(axis, {"display reference line": self._subtract(end, start)})
                for name in ("position_scale", "position_offset"):
                    value = kwargs[name]
                    if isinstance(value, list):
                        if len(value) != 1:
                            raise ValueError(f"Type 1 rod-pose {name} must contain exactly one value.")
                        value = value[0]
                    if not math.isfinite(value) or (name == "position_scale" and abs(value) <= 1.0e-8):
                        raise ValueError(f"Type 1 rod-pose {name} must be finite; position_scale must be non-zero.")
                kwargs["joint_axes"] = [axis]
                kwargs["reference_line_start"] = start
                kwargs["reference_line_end"] = end
                kwargs["joint_position_limits"] = [list(self.read_revolute_joint_limits(joint_prim_path))]
        return kwargs

    def _calibrate_linear_display(self, root: str, path: str, start_path: str, end_path: str) -> dict[str, Any]:
        usd_physics, usd_geom = self._pxr()
        joint = usd_physics.PrismaticJoint(self._prim(path))
        if not joint:
            raise ValueError(f"Display '{path}' is not a UsdPhysics.PrismaticJoint.")
        if joint.GetJointEnabledAttr().Get() is False:
            raise ValueError(f"Display '{path}' is disabled in USD.")
        if not math.isclose(usd_geom.GetStageMetersPerUnit(self._stage), 1.0, abs_tol=1.0e-9):
            raise ValueError("Linear display calibration requires a metre-based USD stage (metersPerUnit=1).")
        bodies = [self._relationship_target(joint.GetBody0Rel()), self._relationship_target(joint.GetBody1Rel())]
        if bodies[0] == bodies[1]:
            raise ValueError(f"Display '{path}' must connect two distinct bodies.")
        # Removing the slider identifies its root-side body without assuming body0 is the parent.
        chains = [self._body_joint_chain(root, body, excluded=path) for body in bodies]
        candidates = [index for index, chain in enumerate(chains) if chain is not None]
        if len(candidates) != 1:
            raise ValueError(
                f"Display '{path}' has ambiguous root-side topology: exactly one body must connect to '{root}' "
                "without crossing this slider. Check duplicate/closed-loop joints and the selected root."
            )
        parent_index = candidates[0]
        parent, child = bodies[parent_index], bodies[1 - parent_index]
        chain = [*chains[parent_index], (parent, path, child)]
        for body in {root, *(body for edge in chain for body in (edge[0], edge[2]))}:
            matrix = self._world_matrix(body)
            basis = [self._vec3(matrix.TransformDir(self._gf_vec3(axis))) for axis in self._identity_basis()]
            if (
                any(abs(self._norm(axis) - 1.0) > 1.0e-6 for axis in basis)
                or self._dot(self._cross(basis[0], basis[1]), basis[2]) < 1.0 - 1.0e-6
            ):
                raise ValueError(f"Linear display calibration requires unscaled rigid-body Xforms: '{body}'.")
        steps = [self._usd_joint_step(root, *edge) for edge in chain]
        step = steps[-1]
        start, end = self._local_position(root, start_path), self._local_position(root, end_path)
        line = self._subtract(end, start)
        length = self._norm(line)
        if not math.isfinite(length) or length <= _EPS:
            raise ValueError(f"Display '{path}' requires distinct finite actuator endpoint markers.")
        positive_axis = [step["sign"] * value for value in step["axis_in_root"]]
        alignment = self._dot(self._normalize(line), positive_axis)
        if abs(alignment) < 1.0 - 1.0e-5:
            raise ValueError(
                f"Display '{path}' axis is not aligned with actuator travel A->B (dot={alignment:.6g}). "
                "Check the joint axis/local frames and endpoint markers."
            )
        scale = math.copysign(1.0, alignment)
        coordinate = step["reference_coordinate"]
        limits = self._prismatic_limits(path)
        if not all(math.isfinite(value) for value in limits):
            self._generation_warnings.append(
                f"Display '{path}' has an unbounded USD stroke; only its finite bounds can be checked."
            )
        if not limits[0] - 1.0e-6 <= coordinate <= limits[1] + 1.0e-6:
            raise ValueError(f"Display '{path}' reference coordinate {coordinate:.9g} m exceeds USD stroke {limits}.")
        calibration = dict(
            scale=scale,
            offset=coordinate - scale * length,
            length=length,
            coordinate=coordinate,
            steps=steps,
            start_in_parent=self._local_position(parent, start_path),
            end_in_child=self._local_position(child, end_path),
            samples=0,
            max_error=0.0,
            min_position=math.inf,
            max_position=-math.inf,
        )
        self._linear_display_calibrations[path] = calibration
        return calibration

    def _body_joint_chain(self, root: str, target: str, *, excluded: str) -> list | None:
        """Find an unambiguous enabled USD joint path, allowing either body ordering and fixed attachments."""

        if self._joint_graph is None:
            usd_physics, _ = self._pxr()
            self._joint_graph = {}
            for prim in self._stage.Traverse():
                joint = usd_physics.Joint(prim)
                if not joint or joint.GetJointEnabledAttr().Get() is False:
                    continue
                first, second = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                if len(first) != 1 or len(second) != 1:
                    continue
                first, second, path = str(first[0]), str(second[0]), str(prim.GetPath())
                self._joint_graph.setdefault(first, []).append((path, second))
                self._joint_graph.setdefault(second, []).append((path, first))
        pending = [(root, [], {root})]
        found = []
        while pending:
            body, chain, visited = pending.pop()
            if body == target:
                found.append(chain)
                if len(found) > 1:
                    raise ValueError(f"Ambiguous USD joint paths from '{root}' to '{target}'.")
                continue
            for path, child in self._joint_graph.get(body, ()):
                if path != excluded and child not in visited:
                    pending.append((child, [*chain, (body, path, child)], visited | {child}))
        return found[0] if found else None

    def _usd_joint_step(self, root: str, parent: str, path: str, child: str) -> dict[str, Any]:
        """Capture joint-local frames for FK; USD state/drive target attributes are intentionally not used."""

        from pxr import Gf

        usd_physics, _ = self._pxr()
        prim = self._prim(path)
        joint = usd_physics.Joint(prim)
        bodies = [self._relationship_target(joint.GetBody0Rel()), self._relationship_target(joint.GetBody1Rel())]
        if usd_physics.PrismaticJoint(prim):
            joint, kind = usd_physics.PrismaticJoint(prim), "prismatic"
        elif usd_physics.RevoluteJoint(prim):
            joint, kind = usd_physics.RevoluteJoint(prim), "revolute"
        elif usd_physics.FixedJoint(prim):
            kind = "fixed"
        else:
            raise ValueError(f"Display FK path contains unsupported joint '{path}'; expected fixed/revolute/prismatic.")
        axis = [1.0, 0.0, 0.0]
        if kind != "fixed":
            token = joint.GetAxisAttr().Get()
            if token not in _AXES:
                raise ValueError(f"Joint '{path}' has invalid physics:axis {token!r}; author X, Y, or Z explicitly.")
            axis = list(_AXES[token])
        local_frames = []
        for position, rotation in (
            (joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
            (joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()),
        ):
            frame = Gf.Matrix4d(1.0)
            frame.SetRotate(Gf.Quatd(rotation.GetReal(), Gf.Vec3d(rotation.GetImaginary())))
            frame.SetTranslateOnly(Gf.Vec3d(position))
            local_frames.append(frame)
        reference_inverse = self._world_matrix(root).GetInverse()
        frames = [local * self._world_matrix(body) * reference_inverse for local, body in zip(local_frames, bodies)]
        bases = [[self._vec3(frame.TransformDir(self._gf_vec3(v))) for v in self._identity_basis()] for frame in frames]
        axis_in_root = self._apply_basis(bases[0], axis)
        separation = self._subtract(frames[1].ExtractTranslation(), frames[0].ExtractTranslation())
        if kind != "fixed" and self._norm(self._subtract(axis_in_root, self._apply_basis(bases[1], axis))) > 1.0e-4:
            raise ValueError(f"Joint '{path}' has misaligned joint-frame axes in the authored pose.")
        if kind == "prismatic":
            coordinate = self._dot(separation, axis_in_root)
            lateral = [separation[i] - coordinate * axis_in_root[i] for i in range(3)]
            if self._norm(lateral) > _DISPLAY_CLOSURE_TOLERANCE or any(
                self._norm(self._subtract(a, b)) > 1.0e-4 for a, b in zip(*bases)
            ):
                raise ValueError(f"Prismatic joint '{path}' has misaligned joint frames in the reference pose.")
        elif kind == "revolute":
            perpendicular = 1 if axis[0] else 0
            first, second = bases[0][perpendicular], bases[1][perpendicular]
            coordinate = math.atan2(self._dot(axis_in_root, self._cross(first, second)), self._dot(first, second))
        else:
            coordinate = 0.0
        if not math.isfinite(coordinate):
            raise ValueError(f"Joint '{path}' has a non-finite reference coordinate.")
        parent_index = bodies.index(parent)
        return dict(
            path=path,
            kind=kind,
            axis=axis,
            axis_in_root=axis_in_root,
            reference_coordinate=coordinate,
            sign=1.0 if parent_index == 0 else -1.0,
            parent_frame=local_frames[parent_index],
            child_inverse=local_frames[1 - parent_index].GetInverse(),
        )

    def _prismatic_limits(self, path: str) -> tuple[float, float]:
        usd_physics, _ = self._pxr()
        joint = usd_physics.PrismaticJoint(self._prim(path))
        values = (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
        limits = tuple(
            default if value is None else float(value) for value, default in zip(values, (-math.inf, math.inf))
        )
        if any(math.isnan(value) for value in limits) or limits[0] > limits[1]:
            raise ValueError(f"Display '{path}' has invalid USD stroke limits {limits}.")
        return limits

    def _check_linear_display_pose(
        self,
        target: Mapping[str, Any],
        start: Sequence[float],
        end: Sequence[float],
        commands: Mapping[str, float],
        context: str,
    ) -> None:
        """Reconstruct the selected marker points through actual USD joint frames and compare closure."""

        from pxr import Gf

        path = target["joint_prim_path"]
        calibration = self._linear_display_calibrations[path]
        position = float(target["position_scale"]) * self._norm(self._subtract(end, start)) + float(
            target["position_offset"]
        )
        limits = self._prismatic_limits(path)
        if not math.isfinite(position) or not limits[0] - 1.0e-6 <= position <= limits[1] + 1.0e-6:
            raise ValueError(
                f"Display '{path}' requires {position:.9g} m outside USD stroke {limits} {context}. "
                "Narrow the output working range or correct the joint/markers."
            )
        positions = {**commands, path: position}
        pose = Gf.Matrix4d(1.0)
        for index, step in enumerate(calibration["steps"]):
            if index == len(calibration["steps"]) - 1:
                actual_start = pose.Transform(self._gf_vec3(calibration["start_in_parent"]))
            q = step["sign"] * positions.get(step["path"], step["reference_coordinate"])
            motion = Gf.Matrix4d(1.0)
            if step["kind"] == "prismatic":
                motion.SetTranslate(self._gf_vec3(step["axis"]) * q)
            elif step["kind"] == "revolute":
                motion.SetRotate(Gf.Rotation(self._gf_vec3(step["axis"]), math.degrees(q)))
            pose = step["child_inverse"] * motion * step["parent_frame"] * pose
        actual_end = pose.Transform(self._gf_vec3(calibration["end_in_child"]))
        error = max(self._norm(self._subtract(actual_start, start)), self._norm(self._subtract(actual_end, end)))
        if not math.isfinite(error) or error > _DISPLAY_CLOSURE_TOLERANCE:
            raise ValueError(
                f"Display '{path}' USD closure error {error * 1000:.6g} mm exceeds "
                f"{_DISPLAY_CLOSURE_TOLERANCE * 1000:g} mm {context}. "
                "Check rod display targets, scale/offset, joint frames and the physical output-zero pose."
            )
        calibration["samples"] += 1
        calibration["max_error"] = max(calibration["max_error"], error)
        calibration["min_position"] = min(calibration["min_position"], position)
        calibration["max_position"] = max(calibration["max_position"], position)

    def _warn_display_revolute_pair_geometry(self, target: Mapping[str, Any]) -> None:
        axes = [self._normalize(axis) for axis in target["joint_axes"]]
        reference_direction = self._normalize(
            self._subtract(target["reference_line_end"], target["reference_line_start"])
        )
        cosine_term, sine_term = self._display_revolute_pair_coefficients(
            joint_axes=axes,
            reference_line_start=target["reference_line_start"],
            reference_line_end=target["reference_line_end"],
        )
        prefix = f"Display revolute pair {target['joint_names']!r}"
        threshold = _DISPLAY_REVOLUTE_PAIR_MIN_DIRECTIONAL_LEVERAGE
        if self._norm(self._cross(axes[0], axes[1])) < threshold:
            self._generation_warnings.append(
                f"{prefix} has parallel or nearly parallel joint axes. Re-author the USD joint axes."
            )
        for index, axis in enumerate(axes):
            if self._norm(self._cross(axis, reference_direction)) < threshold:
                self._generation_warnings.append(
                    f"{prefix} axis {index} is parallel or nearly parallel to the reference line A->B. "
                    "Re-author the USD axis or exclude the singular reference pose from the working limits."
                )
        leverage = math.hypot(cosine_term, sine_term)
        if leverage < threshold:
            self._generation_warnings.append(
                f"{prefix} has weak second-axis directional leverage h1={leverage:.6f} < {threshold:.6f}. "
                "Re-author the USD joint axes; changing limits alone cannot improve this geometric leverage."
            )

        scale_value = self._float_or_list(target["position_scale"])
        offset_value = self._float_or_list(target["position_offset"])
        scale = scale_value if isinstance(scale_value, list) else [scale_value, scale_value]
        offset = offset_value if isinstance(offset_value, list) else [offset_value, offset_value]
        if len(scale) != 2 or any(not math.isfinite(value) or abs(value) <= 1.0e-8 for value in scale):
            raise ValueError("revolute_pair position_scale must contain two finite non-zero values.")
        if len(offset) != 2 or any(not math.isfinite(value) for value in offset):
            raise ValueError("revolute_pair position_offset must contain two finite values.")
        raw_limits = []
        for index, limits in enumerate(target["joint_position_limits"]):
            lower, upper = sorted((value - offset[index]) / scale[index] for value in limits)
            lower, upper = max(lower, -math.pi), min(upper, math.pi)
            if lower > upper:
                raise ValueError("revolute_pair joint_position_limits do not overlap the raw IK range [-pi, pi].")
            raw_limits.append((lower, upper))

        lower, upper = raw_limits[1]
        phase = math.atan2(sine_term, cosine_term)
        first_singular_angle = phase + math.ceil((lower - phase) / math.pi) * math.pi
        # det(J.T @ J) = (-A*sin(q1) + B*cos(q1))**2; its zeros and interval minimum are analytic.
        if first_singular_angle <= upper + _EPS:
            minimum_leverage = 0.0
        else:
            minimum_leverage = min(
                abs(-cosine_term * math.sin(angle) + sine_term * math.cos(angle)) for angle in (lower, upper)
            )
        if minimum_leverage < threshold:
            self._generation_warnings.append(
                f"{prefix} direction Jacobian is singular or nearly singular within raw second-axis limits "
                f"[{lower:.6f}, {upper:.6f}] rad (minimum directional leverage {minimum_leverage:.6f} < "
                f"{threshold:.6f}). Re-author the USD axes or narrow the joint limits before regenerating. "
                "Runtime IK is analytical and holds the previous pose when no non-singular in-limit solution exists."
            )

    @classmethod
    def calculate_display_revolute_pair_second_axis_leverage(
        cls,
        *,
        joint_axes: Sequence[Sequence[float]],
        reference_line_start: Sequence[float],
        reference_line_end: Sequence[float],
    ) -> float:
        """Measure how strongly the second serial axis can steer the reference-line direction.

        A value near zero means the requested line direction does not reliably determine the second joint
        angle, regardless of the numerical solver. This geometry-wide measure does not exclude posture
        singularities inside the joint limits.
        """

        cosine_term, sine_term = cls._display_revolute_pair_coefficients(
            joint_axes=joint_axes,
            reference_line_start=reference_line_start,
            reference_line_end=reference_line_end,
        )
        return math.hypot(cosine_term, sine_term)

    @classmethod
    def _display_revolute_pair_coefficients(
        cls,
        *,
        joint_axes: Sequence[Sequence[float]],
        reference_line_start: Sequence[float],
        reference_line_end: Sequence[float],
    ) -> tuple[float, float]:
        if len(joint_axes) != 2:
            raise ValueError("Display revolute-pair leverage requires exactly two joint axes.")
        if any(
            not math.isfinite(value)
            for vector in (*joint_axes, reference_line_start, reference_line_end)
            for value in vector
        ):
            raise ValueError("Display revolute-pair axes and reference line must contain finite values.")
        first_axis = cls._normalize(joint_axes[0])
        second_axis = cls._normalize(joint_axes[1])
        reference_direction = cls._normalize(cls._subtract(reference_line_end, reference_line_start))
        cosine_term = cls._dot(first_axis, reference_direction) - cls._dot(first_axis, second_axis) * cls._dot(
            reference_direction, second_axis
        )
        sine_term = cls._dot(first_axis, cls._cross(second_axis, reference_direction))
        return cosine_term, sine_term

    def discover_pitch_roll_joint_paths(
        self,
        *,
        root_link_path: str,
        foot_link_path: str,
        kinematic_joint_order: Sequence[str] = ("pitch", "roll"),
    ) -> dict[str, str]:
        """Find the two-revolute-joint path from root link to foot link.

        The discovered serial chain is assigned to names from
        ``kinematic_joint_order``. For example, if the USD chain is root->roll->pitch->foot,
        pass ``("roll", "pitch")`` so the first discovered joint becomes the roll joint.
        """

        order = list(kinematic_joint_order)
        if sorted(order) != ["pitch", "roll"]:
            raise ValueError("kinematic_joint_order must contain exactly 'pitch' and 'roll'.")

        adjacency: dict[str, list[tuple[str, str]]] = {}
        for joint_path, body0_path, body1_path in self._iter_revolute_joint_connections():
            adjacency.setdefault(body0_path, []).append((body1_path, joint_path))
            adjacency.setdefault(body1_path, []).append((body0_path, joint_path))

        chain = self._search_joint_chain(
            current_link_path=root_link_path,
            foot_link_path=foot_link_path,
            adjacency=adjacency,
            max_depth=len(order),
            visited_links={root_link_path},
            visited_joints=set(),
            joint_path_chain=[],
        )
        if chain is None:
            raise ValueError(
                f"Could not find a {len(order)}-revolute-joint chain from '{root_link_path}' to '{foot_link_path}'."
            )
        return {motion_name: joint_path for motion_name, joint_path in zip(order, chain)}

    def _build_common_kwargs(
        self,
        *,
        transmission_root_link: str,
        foot_link_name: str,
        root_link_path: str,
        foot_link_path: str,
        output_joint_prim_paths: Mapping[str, str] | Sequence[str],
        kinematic_joint_order: Sequence[str],
        output_joint_names: Sequence[str] | None,
    ) -> dict[str, Any]:
        joint_paths = self._joint_paths_by_motion(output_joint_prim_paths)
        joint_axes, joint_positions = self._parse_pitch_roll_chain(
            root_link_path=root_link_path,
            foot_link_path=foot_link_path,
            joint_paths_by_motion=joint_paths,
            kinematic_joint_order=kinematic_joint_order,
        )
        return {
            "transmission_root_link": transmission_root_link,
            "foot_link_name": foot_link_name,
            "output_joint_names": None if output_joint_names is None else list(output_joint_names),
            "output_joint_prim_paths": [joint_paths["pitch"], joint_paths["roll"]],
            "kinematic_joint_order": list(kinematic_joint_order),
            "joint_axes": joint_axes,
            "joint_positions": joint_positions,
            "foot_frame_position": self._local_position(root_link_path, foot_link_path),
            "foot_frame_orientation": self._local_rotation_matrix(root_link_path, foot_link_path),
        }

    def _parse_pitch_roll_chain(
        self,
        *,
        root_link_path: str,
        foot_link_path: str,
        joint_paths_by_motion: Mapping[str, str],
        kinematic_joint_order: Sequence[str],
    ) -> tuple[list[list[float]], list[list[float]]]:
        axes: list[list[float]] = []
        positions: list[list[float]] = []
        current_link_path = root_link_path

        for motion_name in kinematic_joint_order:
            joint_path = joint_paths_by_motion[motion_name]
            joint = self._revolute_joint(joint_path)
            body0_path = self._relationship_target(joint.GetBody0Rel())
            body1_path = self._relationship_target(joint.GetBody1Rel())
            axis = self._axis_vector(joint.GetAxisAttr().Get())
            parent_link_path = current_link_path

            if current_link_path == body0_path:
                local_pos = self._vec3(joint.GetLocalPos0Attr().Get())
                local_rot = joint.GetLocalRot0Attr().Get()
                current_link_path = body1_path
            elif current_link_path == body1_path:
                local_pos = self._vec3(joint.GetLocalPos1Attr().Get())
                local_rot = joint.GetLocalRot1Attr().Get()
                axis = [-value for value in axis]
                current_link_path = body0_path
            else:
                raise ValueError(
                    f"Joint '{joint_path}' does not connect from current chain link '{current_link_path}'."
                )

            axis_in_parent = self._rotate_vector(local_rot, axis)
            positions.append(self._point_in_reference(root_link_path, parent_link_path, local_pos))
            axes.append(self._direction_in_reference(root_link_path, parent_link_path, axis_in_parent))

        if current_link_path != foot_link_path:
            raise ValueError(
                f"Pitch/roll joint chain ended at '{current_link_path}', expected foot link '{foot_link_path}'."
            )
        return axes, positions

    def _parse_single_revolute_joint(
        self,
        *,
        root_link_path: str,
        output_link_path: str,
        joint_prim_path: str,
    ) -> tuple[list[float], list[float]]:
        """Return the physical root-to-output axis and pivot point in the root frame."""

        joint = self._revolute_joint(joint_prim_path)
        body0_path = self._relationship_target(joint.GetBody0Rel())
        body1_path = self._relationship_target(joint.GetBody1Rel())
        axis = self._axis_vector(joint.GetAxisAttr().Get())

        if root_link_path == body0_path and output_link_path == body1_path:
            local_position = self._vec3(joint.GetLocalPos0Attr().Get())
            local_rotation = joint.GetLocalRot0Attr().Get()
        elif root_link_path == body1_path and output_link_path == body0_path:
            local_position = self._vec3(joint.GetLocalPos1Attr().Get())
            local_rotation = joint.GetLocalRot1Attr().Get()
            axis = [-value for value in axis]
        else:
            raise ValueError(
                f"Joint '{joint_prim_path}' does not directly connect root '{root_link_path}' "
                f"to output '{output_link_path}'."
            )

        axis_in_root = self._rotate_vector(local_rotation, axis)
        return (
            self._direction_in_reference(root_link_path, root_link_path, axis_in_root),
            self._point_in_reference(root_link_path, root_link_path, local_position),
        )

    def _iter_revolute_joint_connections(self) -> list[tuple[str, str, str]]:
        usd_physics, _ = self._pxr()
        connections = []
        for prim in self._stage.Traverse():
            joint = usd_physics.RevoluteJoint(prim)
            if not joint:
                continue
            try:
                body0_path = self._relationship_target(joint.GetBody0Rel())
                body1_path = self._relationship_target(joint.GetBody1Rel())
            except ValueError:
                continue
            connections.append((str(prim.GetPath()), body0_path, body1_path))
        return connections

    def _parse_display_revolute_pair_axes(
        self,
        *,
        reference_prim_path: str,
        joint_prim_paths: Sequence[str],
    ) -> list[list[float]]:
        """Return parent-to-child display-joint axes in the reference frame."""

        joints = [self._revolute_joint(path) for path in joint_prim_paths]
        body_paths = []
        for path, joint in zip(joint_prim_paths, joints):
            body0_path = self._relationship_target(joint.GetBody0Rel())
            body1_path = self._relationship_target(joint.GetBody1Rel())
            if body0_path == body1_path:
                raise ValueError(f"Display revolute joint '{path}' must connect two distinct rigid bodies.")
            body_paths.append((body0_path, body1_path))

        shared_body_paths = set(body_paths[0]).intersection(body_paths[1])
        if len(shared_body_paths) != 1:
            raise ValueError(
                "Display revolute pair joints "
                f"'{joint_prim_paths[0]}' and '{joint_prim_paths[1]}' must share exactly one intermediate rigid "
                f"body; found {len(shared_body_paths)}. Provide the two-joint serial chain in parent-to-child order."
            )

        intermediate_body_path = next(iter(shared_body_paths))
        first_parent_path = next(path for path in body_paths[0] if path != intermediate_body_path)
        return [
            self._revolute_axis_from_parent_in_reference(
                reference_prim_path=reference_prim_path,
                joint_prim_path=joint_prim_paths[0],
                parent_body_path=first_parent_path,
            ),
            self._revolute_axis_from_parent_in_reference(
                reference_prim_path=reference_prim_path,
                joint_prim_path=joint_prim_paths[1],
                parent_body_path=intermediate_body_path,
            ),
        ]

    def _rigidly_connected_bodies(self, link_path: str) -> set[str]:
        """Find reference-equivalent bodies joined by enabled USD fixed joints."""

        usd_physics, _ = self._pxr()
        adjacency: dict[str, set[str]] = {}
        for prim in self._stage.Traverse():
            joint = usd_physics.FixedJoint(prim)
            if not joint or joint.GetJointEnabledAttr().Get() is False:
                continue
            body0 = joint.GetBody0Rel().GetTargets()
            body1 = joint.GetBody1Rel().GetTargets()
            if len(body0) != 1 or len(body1) != 1:
                continue
            first, second = str(body0[0]), str(body1[0])
            adjacency.setdefault(first, set()).add(second)
            adjacency.setdefault(second, set()).add(first)
        connected = {link_path}
        pending = [link_path]
        while pending:
            for neighbor in adjacency.get(pending.pop(), ()):
                if neighbor not in connected:
                    connected.add(neighbor)
                    pending.append(neighbor)
        return connected

    def _type1_display_joint_reference(
        self,
        *,
        reference_prim_path: str,
        joint_prim_path: str,
        motion_reference_path: str,
        home_line: Sequence[float],
    ) -> tuple[list[float], list[float]]:
        """Derive the signed display axis and rod direction at USD DOF zero."""

        joint = self._revolute_joint(joint_prim_path)
        bodies = [self._relationship_target(joint.GetBody0Rel()), self._relationship_target(joint.GetBody1Rel())]
        if bodies[0] == bodies[1]:
            raise ValueError("Type 1 display revolute joints must connect two distinct rigid bodies.")
        if motion_reference_path in bodies:
            parent_index = bodies.index(motion_reference_path)
        else:
            connected = self._rigidly_connected_bodies(motion_reference_path)
            candidates = [index for index, body in enumerate(bodies) if body in connected]
            if len(candidates) != 1:
                raise ValueError(
                    f"Cannot resolve the reference body of display joint '{joint_prim_path}': exactly one body "
                    f"must be rigidly connected to '{motion_reference_path}'."
                )
            parent_index = candidates[0]

        joint_bases = [
            [
                self._direction_in_reference(reference_prim_path, body, self._rotate_vector(rotation, basis_axis))
                for basis_axis in self._identity_basis()
            ]
            for body, rotation in zip(bodies, (joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()))
        ]
        parent_basis = joint_bases[parent_index]
        child_basis = joint_bases[1 - parent_index]
        local_axis = self._axis_vector(joint.GetAxisAttr().Get())
        axis = self._apply_basis(parent_basis, local_axis)
        if self._norm(self._subtract(axis, self._apply_basis(child_basis, local_axis))) > 1.0e-4:
            raise ValueError(f"Display joint '{joint_prim_path}' has misaligned joint-frame axes in the authored pose.")
        if parent_index == 1:
            axis = [-value for value in axis]
        # At DOF zero the two joint frames coincide. Express the home rod in the current
        # child joint frame, then place it in the parent joint frame to recover its zero line.
        zero_line = self._apply_basis(parent_basis, [self._dot(home_line, basis_axis) for basis_axis in child_basis])
        return axis, zero_line

    def _revolute_axis_from_parent_in_reference(
        self,
        *,
        reference_prim_path: str,
        joint_prim_path: str,
        parent_body_path: str,
    ) -> list[float]:
        """Return the physical parent-to-child axis for a positive USD joint coordinate."""

        joint = self._revolute_joint(joint_prim_path)
        body0_path = self._relationship_target(joint.GetBody0Rel())
        body1_path = self._relationship_target(joint.GetBody1Rel())
        axis = self._axis_vector(joint.GetAxisAttr().Get())

        if parent_body_path == body0_path:
            local_rotation = joint.GetLocalRot0Attr().Get()
        elif parent_body_path == body1_path:
            local_rotation = joint.GetLocalRot1Attr().Get()
            axis = [-value for value in axis]
        else:
            raise ValueError(
                f"Display revolute joint '{joint_prim_path}' does not connect parent body '{parent_body_path}'."
            )

        axis_in_parent = self._rotate_vector(local_rotation, axis)
        return self._direction_in_reference(reference_prim_path, parent_body_path, axis_in_parent)

    @classmethod
    def _validate_point_on_axis(
        cls,
        *,
        point: Sequence[float],
        axis_origin: Sequence[float],
        axis: Sequence[float],
        name: str,
    ) -> None:
        offset = cls._subtract(point, axis_origin)
        axial = cls._dot(offset, axis)
        perpendicular = [offset[index] - axial * axis[index] for index in range(3)]
        tolerance = 1.0e-4 + 1.0e-3 * cls._norm(offset)
        if cls._norm(perpendicular) > tolerance:
            raise ValueError(f"{name} must lie on the parsed output revolute joint axis.")

    @classmethod
    def _validate_planar_vectors(cls, axis: Sequence[float], vectors_by_name: Mapping[str, Sequence[float]]) -> None:
        for name, vector in vectors_by_name.items():
            length = cls._norm(vector)
            if length <= _EPS:
                raise ValueError(f"{name} must have non-zero length.")
            tolerance = 1.0e-4 + 1.0e-3 * length
            if abs(cls._dot(vector, axis)) > tolerance:
                raise ValueError(f"{name} must lie in the plane normal to the output joint axis.")

    @classmethod
    def _validate_four_bar_home_branch(
        cls,
        input_pivot: Sequence[float],
        driven_pin: Sequence[float],
        output_pin: Sequence[float],
    ) -> None:
        input_length = cls._norm(cls._subtract(driven_pin, input_pivot))
        coupler_length = cls._norm(cls._subtract(output_pin, driven_pin))
        center_distance = cls._norm(cls._subtract(output_pin, input_pivot))
        if center_distance <= _EPS:
            raise ValueError("Four-bar output pin must differ from the input pivot at the home pose.")
        minimum_reach = abs(input_length - coupler_length)
        maximum_reach = input_length + coupler_length
        margin = min(center_distance - minimum_reach, maximum_reach - center_distance)
        if margin < -1.0e-6:
            raise ValueError("Four-bar home markers do not form a reachable closed linkage.")
        if margin <= 1.0e-6:
            raise ValueError("Four-bar home markers are at a branch-indeterminate toggle position.")

    def _search_joint_chain(
        self,
        *,
        current_link_path: str,
        foot_link_path: str,
        adjacency: Mapping[str, Sequence[tuple[str, str]]],
        max_depth: int,
        visited_links: set[str],
        visited_joints: set[str],
        joint_path_chain: list[str],
    ) -> list[str] | None:
        if current_link_path == foot_link_path:
            return list(joint_path_chain) if len(joint_path_chain) == max_depth else None
        if len(joint_path_chain) >= max_depth:
            return None

        for next_link_path, joint_path in adjacency.get(current_link_path, ()):
            if next_link_path in visited_links or joint_path in visited_joints:
                continue
            result = self._search_joint_chain(
                current_link_path=next_link_path,
                foot_link_path=foot_link_path,
                adjacency=adjacency,
                max_depth=max_depth,
                visited_links={*visited_links, next_link_path},
                visited_joints={*visited_joints, joint_path},
                joint_path_chain=[*joint_path_chain, joint_path],
            )
            if result is not None:
                return result
        return None

    def _local_position(self, reference_prim_path: str, target_prim_path: str) -> list[float]:
        return self._point_in_reference(reference_prim_path, target_prim_path, (0.0, 0.0, 0.0))

    def _local_direction(
        self, reference_prim_path: str, target_prim_path: str, direction: Sequence[float]
    ) -> list[float]:
        return self._direction_in_reference(reference_prim_path, target_prim_path, direction)

    def _local_rotation_matrix(self, reference_prim_path: str, target_prim_path: str) -> list[list[float]]:
        columns = [
            self._local_direction(reference_prim_path, target_prim_path, (1.0, 0.0, 0.0)),
            self._local_direction(reference_prim_path, target_prim_path, (0.0, 1.0, 0.0)),
            self._local_direction(reference_prim_path, target_prim_path, (0.0, 0.0, 1.0)),
        ]
        return [[columns[column][row] for column in range(3)] for row in range(3)]

    def _point_in_reference(
        self, reference_prim_path: str, source_prim_path: str, point: Sequence[float]
    ) -> list[float]:
        reference_world = self._world_matrix(reference_prim_path)
        source_world = self._world_matrix(source_prim_path)
        # Match Isaac Lab's USD transform convention: prim in reference frame is
        # computed as prim_tf * ref_tf.GetInverse().
        local_matrix = source_world * reference_world.GetInverse()
        point_vector = self._vec3(local_matrix.TransformDir(self._gf_vec3(point)))
        translation = self._vec3(local_matrix.ExtractTranslation())
        return [point_vector[index] + translation[index] for index in range(3)]

    def _direction_in_reference(
        self, reference_prim_path: str, source_prim_path: str, direction: Sequence[float]
    ) -> list[float]:
        reference_world_basis = self._rigid_world_basis(reference_prim_path)
        source_world_basis = self._rigid_world_basis(source_prim_path)
        direction_world = self._apply_basis(source_world_basis, direction)
        direction_in_reference = [self._dot(direction_world, axis) for axis in reference_world_basis]
        return self._normalize(direction_in_reference)

    def _rigid_world_basis(self, prim_path: str) -> list[list[float]]:
        """Return USD's proper world rotation after removing scale and shear."""

        cached_basis = self._rigid_world_basis_cache.get(prim_path)
        if cached_basis is not None:
            return cached_basis

        try:
            rigid_world = self._world_matrix(prim_path).RemoveScaleShear()
        except Exception as exc:
            raise ValueError(f"Xform '{prim_path}' cannot be decomposed into a USD rigid rotation.") from exc
        basis = [self._vec3(rigid_world.TransformDir(self._gf_vec3(axis))) for axis in self._identity_basis()]
        basis = self._validate_proper_basis(basis, name=f"Xform '{prim_path}'")
        self._rigid_world_basis_cache[prim_path] = basis
        return basis

    def _world_matrix(self, prim_path: str):
        if self._xform_cache is None:
            _, usd_geom = self._pxr()
            self._xform_cache = usd_geom.XformCache()
        prim = self._prim(prim_path)
        return self._xform_cache.GetLocalToWorldTransform(prim)

    def _revolute_joint(self, prim_path: str):
        usd_physics, _ = self._pxr()
        prim = self._prim(prim_path)
        joint = usd_physics.RevoluteJoint(prim)
        if not joint:
            raise ValueError(f"Prim '{prim_path}' is not a UsdPhysics.RevoluteJoint.")
        return joint

    def _prim(self, prim_path: str):
        prim = self._stage.GetPrimAtPath(prim_path)
        if not prim:
            raise ValueError(f"USD prim '{prim_path}' does not exist.")
        return prim

    @staticmethod
    def _link_paths(link_prim_paths: LinkPrimPaths | Mapping[str, str]) -> LinkPrimPaths:
        if isinstance(link_prim_paths, LinkPrimPaths):
            return link_prim_paths
        return LinkPrimPaths(link_prim_paths)

    @staticmethod
    def _joint_paths_by_motion(output_joint_prim_paths: Mapping[str, str] | Sequence[str]) -> dict[str, str]:
        if isinstance(output_joint_prim_paths, Mapping):
            return {
                "pitch": output_joint_prim_paths["pitch"],
                "roll": output_joint_prim_paths["roll"],
            }
        if len(output_joint_prim_paths) != 2:
            raise ValueError("output_joint_prim_paths must provide exactly pitch and roll joint paths.")
        return {
            "pitch": output_joint_prim_paths[0],
            "roll": output_joint_prim_paths[1],
        }

    @staticmethod
    def _relationship_target(relationship: Any) -> str:
        targets = relationship.GetTargets()
        if len(targets) != 1:
            raise ValueError(f"Expected one relationship target, got {len(targets)}.")
        return str(targets[0])

    @staticmethod
    def _axis_vector(axis: Any) -> list[float]:
        if isinstance(axis, str):
            try:
                return list(_AXES[axis.upper()])
            except KeyError as exc:
                raise ValueError(f"Unsupported revolute axis token: {axis!r}") from exc
        return ParallelTransmissionUsdCfgGenerator._vec3(axis)

    @staticmethod
    def _derive_crank_calibration(
        *,
        motor_centers: Sequence[Sequence[float]],
        crank_pin_references: Sequence[Sequence[float]],
        crank_y_axes: Sequence[Sequence[float]],
        crank_z_axes: Sequence[Sequence[float]],
        root_frame_foot_anchors: Sequence[Sequence[float]],
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        crank_radius = []
        motor_phase_offset = []
        rod_length = []
        branch_sign = []
        for center, pin, y_axis, z_axis, foot_anchor in zip(
            motor_centers,
            crank_pin_references,
            crank_y_axes,
            crank_z_axes,
            root_frame_foot_anchors,
        ):
            pin_vector = [pin[index] - center[index] for index in range(3)]
            y_component = sum(pin_vector[index] * y_axis[index] for index in range(3))
            z_component = sum(pin_vector[index] * z_axis[index] for index in range(3))
            radius = math.sqrt(y_component * y_component + z_component * z_component)
            if radius <= _EPS:
                raise ValueError("crank_pin_reference_xform must be offset from motor_center_xform in the crank plane.")
            phase = math.atan2(-y_component, z_component)
            delta = [center[index] - foot_anchor[index] for index in range(3)]
            gamma = math.atan2(
                -sum(delta[index] * y_axis[index] for index in range(3)),
                sum(delta[index] * z_axis[index] for index in range(3)),
            )
            # Select the reference pin's gamma +/- acos branch and its fixed 2*pi phase interval.
            phase_delta = math.atan2(math.sin(phase - gamma), math.cos(phase - gamma))
            branch_sign.append(1.0 if phase_delta >= 0.0 else -1.0)
            crank_radius.append(radius)
            motor_phase_offset.append(gamma + phase_delta)
            rod_length.append(math.sqrt(sum((pin[index] - foot_anchor[index]) ** 2 for index in range(3))))
        return crank_radius, motor_phase_offset, rod_length, branch_sign

    @staticmethod
    def _rotate_vector(quaternion: Any, vector: Sequence[float]) -> list[float]:
        if quaternion is None:
            return list(vector)
        real = float(quaternion.GetReal())
        imaginary = ParallelTransmissionUsdCfgGenerator._vec3(quaternion.GetImaginary())
        uv = sum(imaginary[index] * vector[index] for index in range(3))
        uu = sum(value * value for value in imaginary)
        cross = (
            imaginary[1] * vector[2] - imaginary[2] * vector[1],
            imaginary[2] * vector[0] - imaginary[0] * vector[2],
            imaginary[0] * vector[1] - imaginary[1] * vector[0],
        )
        rotated = [
            2.0 * uv * imaginary[index] + (real * real - uu) * vector[index] + 2.0 * real * cross[index]
            for index in range(3)
        ]
        return ParallelTransmissionUsdCfgGenerator._normalize(rotated)

    @staticmethod
    def _identity_basis() -> list[list[float]]:
        """Return local X/Y/Z axes expressed in an identical parent frame."""

        return [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

    @classmethod
    def _apply_basis(cls, basis: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
        """Express a basis-local vector in the basis parent frame."""

        if len(basis) != 3 or any(len(axis) != 3 for axis in basis) or len(vector) != 3:
            raise ValueError("A 3D basis must contain three 3D axes and transform a 3D vector.")
        return [
            float(sum(vector[axis_index] * basis[axis_index][component] for axis_index in range(3)))
            for component in range(3)
        ]

    @classmethod
    def _validate_proper_basis(
        cls,
        basis: Sequence[Sequence[float]],
        *,
        name: str,
    ) -> list[list[float]]:
        """Validate and normalize a USD rigid-rotation basis."""

        if len(basis) != 3 or any(len(axis) != 3 for axis in basis):
            raise ValueError(f"{name} must define three 3D basis axes.")

        normalized = [cls._normalize(cls._vec3(axis)) for axis in basis]
        for first_index in range(3):
            for second_index in range(first_index + 1, 3):
                if abs(cls._dot(normalized[first_index], normalized[second_index])) > 1.0e-6:
                    raise ValueError(f"{name} RemoveScaleShear() result is not orthogonal.")

        determinant = cls._dot(cls._cross(normalized[0], normalized[1]), normalized[2])
        if not math.isclose(determinant, 1.0, abs_tol=1.0e-6):
            raise ValueError(
                f"{name} RemoveScaleShear() result is not a proper rotation (determinant={determinant:.6g})."
            )
        return normalized

    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        norm = ParallelTransmissionUsdCfgGenerator._norm(vector)
        if norm <= _EPS:
            raise ValueError("Expected a non-zero vector.")
        return [float(value / norm) for value in vector]

    @staticmethod
    def _subtract(left: Sequence[float], right: Sequence[float]) -> list[float]:
        return [float(left[index] - right[index]) for index in range(3)]

    @staticmethod
    def _dot(left: Sequence[float], right: Sequence[float]) -> float:
        return float(sum(left[index] * right[index] for index in range(3)))

    @staticmethod
    def _cross(left: Sequence[float], right: Sequence[float]) -> list[float]:
        return [
            float(left[1] * right[2] - left[2] * right[1]),
            float(left[2] * right[0] - left[0] * right[2]),
            float(left[0] * right[1] - left[1] * right[0]),
        ]

    @staticmethod
    def _norm(vector: Sequence[float]) -> float:
        return math.sqrt(sum(value * value for value in vector))

    @staticmethod
    def _vec3(value: Any) -> list[float]:
        return [float(value[0]), float(value[1]), float(value[2])]

    @staticmethod
    def _float_or_list(value: float | Sequence[float]) -> float | list[float]:
        if isinstance(value, str):
            raise TypeError("Expected float or sequence of floats, got string.")
        if isinstance(value, Sequence):
            return [float(item) for item in value]
        return float(value)

    @staticmethod
    def _gf_vec3(value: Sequence[float]):
        from pxr import Gf

        return Gf.Vec3d(float(value[0]), float(value[1]), float(value[2]))

    @staticmethod
    def _pxr():
        from pxr import UsdGeom, UsdPhysics

        return UsdPhysics, UsdGeom
