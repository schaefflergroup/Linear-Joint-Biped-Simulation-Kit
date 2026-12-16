# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab_parallel_transmission_cfg.generator import ParallelTransmissionUsdCfgGenerator  # noqa: E402


class _Attribute:
    def __init__(self, value: Any):
        self._value = value

    def Get(self) -> Any:
        return self._value


class _Relationship:
    def __init__(self, target: str):
        self._target = target

    def GetTargets(self) -> list[str]:
        return [self._target]


class _Quaternion:
    def __init__(self, real: float, imaginary: tuple[float, float, float]):
        self._real = real
        self._imaginary = imaginary

    def GetReal(self) -> float:
        return self._real

    def GetImaginary(self) -> tuple[float, float, float]:
        return self._imaginary


class _Joint:
    def __init__(
        self,
        body0: str,
        body1: str,
        *,
        axis: str = "X",
        local_rot0: _Quaternion | None = None,
        local_rot1: _Quaternion | None = None,
    ):
        self._body0 = _Relationship(body0)
        self._body1 = _Relationship(body1)
        self._axis = _Attribute(axis)
        self._local_rot0 = _Attribute(local_rot0)
        self._local_rot1 = _Attribute(local_rot1)

    def GetBody0Rel(self) -> _Relationship:
        return self._body0

    def GetBody1Rel(self) -> _Relationship:
        return self._body1

    def GetAxisAttr(self) -> _Attribute:
        return self._axis

    def GetLocalRot0Attr(self) -> _Attribute:
        return self._local_rot0

    def GetLocalRot1Attr(self) -> _Attribute:
        return self._local_rot1


class _JointGenerator(ParallelTransmissionUsdCfgGenerator):
    def __init__(self, joints: dict[str, _Joint]):
        super().__init__(stage=None)
        self._joints = joints
        self.direction_sources: list[str] = []

    def _revolute_joint(self, prim_path: str) -> _Joint:
        return self._joints[prim_path]

    def _direction_in_reference(
        self,
        reference_prim_path: str,
        source_prim_path: str,
        direction: list[float],
    ) -> list[float]:
        del reference_prim_path
        self.direction_sources.append(source_prim_path)
        return self._normalize(direction)


class _Matrix:
    def __init__(
        self,
        basis: list[list[float]],
        *,
        rigid_basis: list[list[float]] | None = None,
    ):
        self._basis = basis
        self._rigid_basis = basis if rigid_basis is None else rigid_basis
        self.remove_scale_shear_calls = 0

    def RemoveScaleShear(self) -> _Matrix:
        self.remove_scale_shear_calls += 1
        return _Matrix(self._rigid_basis)

    def TransformDir(self, direction: list[float]) -> list[float]:
        return [
            sum(direction[axis_index] * self._basis[axis_index][component] for axis_index in range(3))
            for component in range(3)
        ]


class _BasisGenerator(ParallelTransmissionUsdCfgGenerator):
    def __init__(self, matrices: dict[str, _Matrix]):
        super().__init__(stage=None)
        self._matrices = matrices

    def _world_matrix(self, prim_path: str) -> _Matrix:
        return self._matrices[prim_path]

    @staticmethod
    def _gf_vec3(value: list[float]) -> list[float]:
        return value


def _assert_vector(actual: list[float], expected: list[float]) -> None:
    assert actual == pytest.approx(expected, abs=1.0e-12)


def _assert_basis(actual: list[list[float]], expected: list[list[float]]) -> None:
    assert len(actual) == len(expected)
    for actual_axis, expected_axis in zip(actual, expected):
        _assert_vector(actual_axis, expected_axis)


def test_rigid_world_basis_uses_usd_remove_scale_shear_for_reflection() -> None:
    raw_reflection = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    usd_rigid_rotation = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    matrix = _Matrix(raw_reflection, rigid_basis=usd_rigid_rotation)
    generator = _BasisGenerator({"/mirrored": matrix})

    first = generator._rigid_world_basis("/mirrored")
    second = generator._rigid_world_basis("/mirrored")

    _assert_basis(first, usd_rigid_rotation)
    assert second is first
    assert matrix.remove_scale_shear_calls == 1


def test_direction_in_reference_uses_usd_rigid_world_bases() -> None:
    identity = ParallelTransmissionUsdCfgGenerator._identity_basis()
    source_raw = [[-2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]
    source_rigid = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    generator = _BasisGenerator(
        {
            "/reference": _Matrix(identity),
            "/source": _Matrix(source_raw, rigid_basis=source_rigid),
        }
    )

    direction = generator._direction_in_reference("/reference", "/source", [0.0, 1.0, 0.0])

    _assert_vector(direction, [0.0, -1.0, 0.0])


def test_display_pair_axes_follow_parent_to_child_body_topology() -> None:
    generator = _JointGenerator(
        {
            "/pitch": _Joint("/root", "/middle", axis="Y"),
            "/roll": _Joint("/middle", "/tip", axis="Z"),
        }
    )

    axes = generator._parse_display_revolute_pair_axes(
        reference_prim_path="/reference",
        joint_prim_paths=["/pitch", "/roll"],
    )

    _assert_basis(axes, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert generator.direction_sources == ["/root", "/middle"]


def test_display_pair_axes_preserve_opposite_mirrored_joint_signs() -> None:
    half_sqrt_two = math.sqrt(0.5)
    rotate_x_to_y = _Quaternion(half_sqrt_two, (0.0, 0.0, half_sqrt_two))
    generator = _JointGenerator(
        {
            "/pitch": _Joint(
                "/middle",
                "/root",
                axis="X",
                local_rot1=rotate_x_to_y,
            ),
            "/roll": _Joint("/tip", "/middle", axis="Z"),
        }
    )

    axes = generator._parse_display_revolute_pair_axes(
        reference_prim_path="/reference",
        joint_prim_paths=["/pitch", "/roll"],
    )

    _assert_vector(axes[0], [0.0, -1.0, 0.0])
    _assert_vector(axes[1], [0.0, 0.0, -1.0])
    assert generator.direction_sources == ["/root", "/middle"]


@pytest.mark.parametrize(
    ("joints", "message"),
    [
        (
            {
                "/first": _Joint("/a", "/b"),
                "/second": _Joint("/c", "/d"),
            },
            "share exactly one intermediate rigid body",
        ),
        (
            {
                "/first": _Joint("/a", "/b"),
                "/second": _Joint("/b", "/a"),
            },
            "share exactly one intermediate rigid body",
        ),
        (
            {
                "/first": _Joint("/a", "/a"),
                "/second": _Joint("/a", "/b"),
            },
            "must connect two distinct rigid bodies",
        ),
    ],
)
def test_display_pair_rejects_invalid_topology(joints: dict[str, _Joint], message: str) -> None:
    generator = _JointGenerator(joints)

    with pytest.raises(ValueError, match=message):
        generator._parse_display_revolute_pair_axes(
            reference_prim_path="/reference",
            joint_prim_paths=["/first", "/second"],
        )


@pytest.mark.parametrize(
    ("basis", "message"),
    [
        (
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "not a proper rotation",
        ),
        (
            [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "not orthogonal",
        ),
    ],
)
def test_rigid_basis_rejects_invalid_remove_scale_shear_result(basis: list[list[float]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ParallelTransmissionUsdCfgGenerator._validate_proper_basis(basis, name="bad")


def _build_type1_rod_target(
    monkeypatch, *, source="linear_rod_pose", reversed_bodies=False, visual_zero_angle=0.0, **overrides
):
    parent = "/output" if source == "coupler_rod_pose" else "/root"
    bodies = ("/rod", parent) if reversed_bodies else (parent, "/rod")
    parent_rotation = _Quaternion(math.cos(visual_zero_angle / 2), (0.0, 0.0, math.sin(visual_zero_angle / 2)))
    rotations = (None, parent_rotation) if reversed_bodies else (parent_rotation, None)
    generator = _JointGenerator(
        {"/rod_joint": _Joint(*bodies, axis="Z", local_rot0=rotations[0], local_rot1=rotations[1])}
    )
    positions = {"/start": [0.4, -0.2, 0.0], "/end": [0.6, -0.1, 0.0]}
    monkeypatch.setattr(generator, "_local_position", lambda root, path: positions[path])
    monkeypatch.setattr(generator, "read_revolute_joint_limits", lambda path: (-0.8, 0.9))
    monkeypatch.setattr(generator, "_rigidly_connected_bodies", lambda path: {path})
    kwargs = dict(
        root_link_path="/root",
        output_link_path="/output",
        joint_names=["rod_joint"],
        joint_type="revolute",
        source=source,
        actuator_index=0,
        joint_prim_path="/rod_joint",
        reference_line_start_xform="/start",
        reference_line_end_xform="/end",
        position_scale=-1.5,
        position_offset=0.23,
    )
    kwargs.update(overrides)
    return generator.build_display_joint_target_kwargs(**kwargs)


@pytest.mark.parametrize("source", ["linear_rod_pose", "input_rocker_pose", "coupler_rod_pose"])
@pytest.mark.parametrize("reversed_bodies", [False, True])
@pytest.mark.parametrize("visual_zero_angle", [0.0, 0.31, -0.4])
def test_type1_rod_target_derives_zero_from_joint_frames(monkeypatch, source, reversed_bodies, visual_zero_angle):
    target = _build_type1_rod_target(
        monkeypatch, source=source, reversed_bodies=reversed_bodies, visual_zero_angle=visual_zero_angle
    )
    assert target["joint_axes"] == [[0.0, 0.0, -1.0 if reversed_bodies else 1.0]]
    assert target["reference_line_start"] == [0.4, -0.2, 0.0]
    assert target["reference_line_end"] == pytest.approx(
        [
            0.4 + 0.2 * math.cos(visual_zero_angle) - 0.1 * math.sin(visual_zero_angle),
            -0.2 + 0.2 * math.sin(visual_zero_angle) + 0.1 * math.cos(visual_zero_angle),
            0.0,
        ]
    )
    assert target["joint_position_limits"] == [[-0.8, 0.9]]
    assert target["position_scale"] == -1.5
    assert target["position_offset"] == 0.23
    assert target["source"] == source


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"joint_type": "prismatic"}, "revolute"),
        ({"source": "coupler_rod_pose", "output_link_path": None}, "output_link_path"),
        ({"source": "coupler_rod_pose", "output_link_path": "/wrong"}, "Cannot resolve the reference body"),
        ({"joint_prim_path": None}, "joint_prim_path"),
        ({"joint_names": ["a", "b"]}, "one joint"),
        ({"reference_line_start_xform": None, "reference_line_end_xform": None}, "linkage start and end markers"),
        ({"reference_line_end_xform": "/start"}, "non-zero"),
        ({"position_scale": 0.0}, "position_scale"),
        ({"position_scale": [1.0, 2.0]}, "position_scale"),
        ({"position_offset": float("nan")}, "position_offset"),
    ],
)
def test_type1_rod_target_rejects_incomplete_or_invalid_calibration(monkeypatch, overrides, message):
    with pytest.raises(ValueError, match=message):
        _build_type1_rod_target(monkeypatch, **overrides)


def test_type1_rod_target_rejects_misaligned_joint_frames():
    rotation = _Quaternion(math.cos(math.pi / 4), (math.sin(math.pi / 4), 0.0, 0.0))
    generator = _JointGenerator({"/joint": _Joint("/root", "/rod", axis="Z", local_rot1=rotation)})
    with pytest.raises(ValueError, match="misaligned joint-frame axes"):
        generator._type1_display_joint_reference(
            reference_prim_path="/root", joint_prim_path="/joint", motion_reference_path="/root", home_line=[1, 0, 0]
        )


def _build_display_target(
    monkeypatch: pytest.MonkeyPatch,
    *,
    axes: list[list[float]] | None = None,
    reference: list[float] | None = None,
    limits: list[list[float]] | None = None,
    scale: float | list[float] = 1.0,
    offset: float | list[float] = 0.0,
) -> tuple[ParallelTransmissionUsdCfgGenerator, dict[str, Any]]:
    axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]] if axes is None else axes
    reference = [0.0, 1.0, 0.0] if reference is None else reference
    limits = [[-0.7, 0.7], [-0.6, 0.6]] if limits is None else limits
    generator = ParallelTransmissionUsdCfgGenerator(stage=None)
    monkeypatch.setattr(generator, "_parse_display_revolute_pair_axes", lambda **kwargs: axes)
    positions = {"/A": [0.0, 0.0, 0.0], "/B": reference}
    monkeypatch.setattr(generator, "_local_position", lambda root, path: positions[path])
    monkeypatch.setattr(generator, "read_revolute_joint_limits", lambda path: tuple(limits[int(path[-1])]))
    target = generator.build_display_joint_target_kwargs(
        root_link_path="/root",
        joint_names=["aim_0", "aim_1"],
        joint_type="revolute_pair",
        source="linear_rod_pose",
        actuator_index=0,
        joint_prim_paths=["/joint_0", "/joint_1"],
        reference_line_start_xform="/A",
        reference_line_end_xform="/B",
        position_scale=scale,
        position_offset=offset,
    )
    return generator, target


def test_display_pair_generates_analytical_ik_without_position_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    generator, target = _build_display_target(monkeypatch)

    assert not generator.generation_warnings
    assert "first_axis_position_weight" not in target
    assert "second_axis_position_weight" not in target
    assert target["joint_position_limits"] == [[-0.7, 0.7], [-0.6, 0.6]]
    assert target["joint_axes"] == [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]


@pytest.mark.parametrize(
    ("reference", "axes", "message"),
    [
        ([0.0, 0.0, 1.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], "axis 0 is parallel"),
        ([0.0, 0.01, 1.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], "axis 0 is parallel"),
        ([1.0, 0.0, 0.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], "axis 1 is parallel"),
        ([1.0, 0.01, 0.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], "axis 1 is parallel"),
        ([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], "parallel or nearly parallel joint axes"),
        ([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]], "parallel or nearly parallel joint axes"),
    ],
)
def test_display_pair_warns_about_parallel_or_near_parallel_geometry(
    monkeypatch: pytest.MonkeyPatch,
    reference: list[float],
    axes: list[list[float]],
    message: str,
) -> None:
    generator, _ = _build_display_target(monkeypatch, axes=axes, reference=reference)

    assert any(message in warning for warning in generator.generation_warnings)
    assert any("direction Jacobian" in warning for warning in generator.generation_warnings)
    assert all("will regularize" not in warning for warning in generator.generation_warnings)


@pytest.mark.parametrize(
    "second_axis_limits",
    [
        [-2.0, 2.0],
        [math.pi / 2, 2.0],
        [-2.0, -math.pi / 2],
        [math.pi / 2 + 0.001, 2.0],
        [-2.0, -math.pi / 2 - 0.001],
    ],
)
def test_display_pair_checks_singularities_inside_limits_and_near_endpoints(
    monkeypatch: pytest.MonkeyPatch, second_axis_limits: list[float]
) -> None:
    generator, _ = _build_display_target(monkeypatch, limits=[[-0.7, 0.7], second_axis_limits])

    assert len(generator.generation_warnings) == 1
    assert "direction Jacobian is singular or nearly singular" in generator.generation_warnings[0]


def test_display_pair_accepts_limits_that_exclude_singularities(monkeypatch: pytest.MonkeyPatch) -> None:
    generator, _ = _build_display_target(monkeypatch, limits=[[-0.7, 0.7], [math.pi / 2 + 0.1, 2.0]])

    assert not generator.generation_warnings


def test_display_pair_singularity_check_converts_scale_and_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    limits = [[-1.0, 1.0], [-3.1, -2.7]]
    generator, target = _build_display_target(monkeypatch, limits=limits, scale=[2.0, -2.0], offset=[0.2, 0.3])

    assert target["joint_position_limits"] == limits
    assert len(generator.generation_warnings) == 1
    assert "[1.500000, 1.700000]" in generator.generation_warnings[0]
    assert "minimum directional leverage 0.000000" in generator.generation_warnings[0]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"scale": [0.0, 1.0]}, "position_scale"),
        ({"scale": [1.0, float("inf")]}, "position_scale"),
        ({"scale": [1.0]}, "position_scale"),
        ({"offset": [0.0, float("nan")]}, "position_offset"),
        ({"offset": [0.0]}, "position_offset"),
        ({"limits": [[-0.7, 0.7], [4.0, 5.0]]}, "do not overlap"),
        ({"reference": [float("nan"), 1.0, 0.0]}, "finite values"),
    ],
)
def test_display_pair_rejects_invalid_ik_metadata(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _build_display_target(monkeypatch, **overrides)


def _limit_generator(lower=-20.0, upper=140.0):
    def attribute(value):
        return SimpleNamespace(Get=lambda: value, HasAuthoredValueOpinion=lambda: value is not None)

    joint = SimpleNamespace(GetLowerLimitAttr=lambda: attribute(lower), GetUpperLimitAttr=lambda: attribute(upper))
    generator = ParallelTransmissionUsdCfgGenerator(None)
    generator._revolute_joint = lambda path: joint
    return generator


@pytest.mark.parametrize("sign, offset", [(1.0, 0.0), (-1.0, 0.27)])
def test_output_limits_load_exact_usd_values_and_map_both_endpoints(sign, offset):
    generator = _limit_generator(-19.999998092651367, 139.99998474121094)
    isaac_limits = generator.read_revolute_joint_limits("/knee")
    assert isaac_limits == (-0.3490658171093523, 2.4434606864759525)
    limits = generator.resolve_output_joint_limits("/knee", joint_sign=sign, joint_position_offset=offset)
    assert limits == tuple(sorted(sign * value + offset for value in isaac_limits))
    assert not generator.generation_warnings


@pytest.mark.parametrize("bounds", [(None, None), (None, 90.0), (-30.0, math.inf), (-math.inf, math.inf)])
def test_unbounded_automatic_limits_preserve_usd_and_strict_display_reader_rejects_them(bounds):
    generator = _limit_generator(*bounds)
    with pytest.raises(ValueError):
        generator.read_revolute_joint_limits("/output")
    assert generator.resolve_output_joint_limits("/output", joint_sign=-1.0, joint_position_offset=0.3) is None
    assert "model limit is omitted" in generator.generation_warnings[0]


@pytest.mark.parametrize("bounds", [(float("nan"), 90.0), (-90.0, float("nan")), (30.0, -30.0)])
def test_invalid_usd_bounds_are_not_silently_treated_as_unbounded(bounds):
    with pytest.raises(ValueError):
        _limit_generator(*bounds).resolve_output_joint_limits("/output", joint_sign=1.0, joint_position_offset=0.0)


@pytest.mark.parametrize("custom", [(-0.35, 2.45), (0.2, -0.2), (float("nan"), 1.0), (0.0, math.inf)])
def test_custom_limits_reject_widened_reversed_and_nonfinite_ranges(custom):
    with pytest.raises(ValueError):
        _limit_generator().resolve_output_joint_limits(
            "/output", joint_sign=1.0, joint_position_offset=0.0, custom_limits=custom
        )


def test_custom_limits_respect_available_one_sided_usd_bound_and_negative_mapping():
    generator = _limit_generator(None, 90.0)
    assert generator.resolve_output_joint_limits(
        "/output", joint_sign=-1.0, joint_position_offset=0.3, custom_limits=(-1.0, 3.0)
    ) == (-1.0, 3.0)
    with pytest.raises(ValueError, match="exceed the USD limits"):
        generator.resolve_output_joint_limits(
            "/output", joint_sign=-1.0, joint_position_offset=0.3, custom_limits=(-2.0, 3.0)
        )


def _knee_range_kwargs(upper=2.4434606864759525):
    driven = [0.11491414718329906, 1.4901161193847656e-08, -0.3589349836111069]
    output = [0.06688052974641323, 2.0191073417663574e-06, -0.42290978133678436]
    return dict(
        joint_axis=[0.0, 1.0, 0.0],
        actuator_mount=[0.021880529820919037, 0.0, -0.06480978429317474],
        input_pivot=[0.005853465758264065, 1.4901161193847656e-08, -0.35754601657390594],
        output_pivot=[0.021880529820919037, 1.4901161193847656e-08, -0.42290978133678436],
        driven_pin_home=driven,
        output_pin_home=output,
        joint_sign=1.0,
        joint_position_offset=0.0,
        output_joint_limit=(-0.3490658171093523, upper),
        display_joint_targets=[
            dict(
                joint_names=["right_knee_cd_revol_jnt"],
                joint_type="revolute",
                source="coupler_rod_pose",
                joint_axes=[[0.0, -1.0, 0.0]],
                reference_line_start=output,
                reference_line_end=driven,
                joint_position_limits=[[-1.5699999084709084, 1.5699999084709084]],
            )
        ],
    )


@pytest.mark.parametrize("sign, offset", [(1.0, 0.0), (-1.0, 0.3)])
@pytest.mark.parametrize("upper, valid", [(2.4434606864759525, True), (2.45, False)])
def test_knee_range_checks_output_relative_c_display_and_mapping(sign, offset, upper, valid):
    kwargs = _knee_range_kwargs(upper)
    kwargs["joint_sign"], kwargs["joint_position_offset"] = sign, offset
    kwargs["output_joint_limit"] = tuple(sorted(sign * value + offset for value in kwargs["output_joint_limit"]))
    generator = ParallelTransmissionUsdCfgGenerator(None)
    if valid:
        generator.validate_linear_linkage_limits(kwargs)
    else:
        with pytest.raises(ValueError, match="right_knee_cd_revol_jnt.*cannot fit its USD limits"):
            generator.validate_linear_linkage_limits(kwargs)


def test_knee_range_check_handles_negative_display_scale_and_offset():
    kwargs = _knee_range_kwargs()
    target = kwargs["display_joint_targets"][0]
    target["position_scale"], target["position_offset"] = [-2.0], [0.3]
    target["joint_position_limits"] = [sorted(-2.0 * value + 0.3 for value in target["joint_position_limits"][0])]
    ParallelTransmissionUsdCfgGenerator(None).validate_linear_linkage_limits(kwargs)


def test_four_bar_range_checks_closure_even_without_display_targets():
    kwargs = _knee_range_kwargs(4.5)
    kwargs["display_joint_targets"] = []
    with pytest.raises(ValueError, match="four-bar closure"):
        ParallelTransmissionUsdCfgGenerator(None).validate_linear_linkage_limits(kwargs)


def test_three_bar_range_keeps_c_relative_angle_constant_and_accepts_equivalent_display_turns():
    kwargs = dict(
        joint_axis=[0.0, 0.0, 1.0],
        output_pivot=[0.0, 0.0, 0.0],
        actuator_mount=[2.0, 0.0, 0.0],
        driven_pin_home=[1.0, 0.0, 0.0],
        output_pin_home=[0.0, 1.0, 0.0],
        joint_sign=1.0,
        joint_position_offset=0.0,
        output_joint_limit=(-0.2, 0.2),
        display_joint_targets=[
            dict(
                joint_names=["coupler"],
                source="coupler_rod_pose",
                joint_axes=[[0.0, 0.0, 1.0]],
                reference_line_start=[0.0, 1.0, 0.0],
                reference_line_end=[1.0, 0.0, 0.0],
                joint_position_limits=[[math.tau - 0.01, math.tau + 0.01]],
            )
        ],
    )
    ParallelTransmissionUsdCfgGenerator(None).validate_linear_linkage_limits(kwargs)
